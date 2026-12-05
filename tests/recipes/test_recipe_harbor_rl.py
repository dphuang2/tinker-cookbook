"""Smoke test for harbor_rl async RL with stable_reinforce and inflight weights.

Exercises the full training-loop-side Harbor relay stack against Tinker without requiring
an external Harbor server or Modal sandbox:
  cli_main -> capture_to_store -> HarborRelayGroupBuilder.run -> _serve_session ->
  Connector (WebSocket) -> capture/proxy (HTTP) -> RelaySession ->
  Tinker SamplingClient (inflight, record_stability_info=True) ->
  assemble_training_data -> forward_backward(loss_fn="stable_reinforce") ->
  optim_step -> CostTracker metrics.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import tinker
from aiohttp import WSMsgType, web
from tinker.types import LossFnType

from tinker_cookbook.recipes.harbor_rl.harbor_env import HarborTask
from tinker_cookbook.recipes.harbor_rl.train import CLIConfig, cli_main

MODEL_NAME = "Qwen/Qwen3.5-4B"
# Long shared system prompt so repeated turns and sibling rollouts can exercise
# prefix-cache hit accounting when Tinker's sampler caches the prompt prefix.
SHARED_SYSTEM_PROMPT = " ".join(
    ["You are a concise assistant answering short verification prompts."] * 40
)


@dataclass
class _FakeRolloutSummary:
    id: str
    rewards: dict[str, float]
    error_type: str | None = None


@dataclass
class _FakeJob:
    job_id: str
    session_id: str
    n_attempts: int
    state: str = "running"
    rollouts: list[_FakeRolloutSummary] = field(default_factory=list)
    task: asyncio.Task[None] | None = None


class _InProcessHarborRelay:
    """Minimal in-process Harbor relay WebSocket server and job driver."""

    def __init__(self, model_name: str, step0_published: asyncio.Event) -> None:
        self.model_name = model_name
        self.step0_published = step0_published
        self.sessions: dict[str, web.WebSocketResponse] = {}
        self.session_connected: dict[str, asyncio.Event] = {}
        self.pending: dict[str, asyncio.Future[tuple[int, bytes]]] = {}
        self.jobs: dict[str, _FakeJob] = {}
        self.job_counter = 0

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        session_id = request.query["session_id"]
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.sessions[session_id] = ws
        self.session_connected.setdefault(session_id, asyncio.Event()).set()

        buffers: dict[str, bytearray] = {}
        statuses: dict[str, int] = {}
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                envelope = json.loads(msg.data)
                req_id = envelope["request_id"]
                msg_type = envelope["type"]
                if msg_type == "response_start":
                    statuses[req_id] = int(envelope["status"])
                    buffers[req_id] = bytearray()
                elif msg_type == "response_chunk":
                    buffers[req_id].extend(base64.b64decode(envelope["body_b64"]))
                elif msg_type == "response_end":
                    fut = self.pending.pop(req_id, None)
                    status = statuses.pop(req_id, 500)
                    body = bytes(buffers.pop(req_id, b""))
                    if fut is not None and not fut.done():
                        fut.set_result((status, body))
                elif msg_type == "error":
                    fut = self.pending.pop(req_id, None)
                    if fut is not None and not fut.done():
                        fut.set_exception(RuntimeError(f"Connector error: {envelope}"))
        finally:
            self.sessions.pop(session_id, None)
        return ws

    async def send_chat(
        self, session_id: str, rollout_id: str, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        connected = self.session_connected.setdefault(session_id, asyncio.Event())
        await asyncio.wait_for(connected.wait(), timeout=30)
        ws = self.sessions[session_id]
        req_id = f"req_{uuid4().hex[:12]}"
        payload = json.dumps(
            {
                "model": self.model_name,
                "max_tokens": 16,
                "system": SHARED_SYSTEM_PROMPT,
                "messages": messages,
            }
        ).encode()
        fut: asyncio.Future[tuple[int, bytes]] = asyncio.get_running_loop().create_future()
        self.pending[req_id] = fut
        await ws.send_json(
            {
                "type": "request",
                "request_id": req_id,
                "rollout_id": rollout_id,
                "method": "POST",
                "target": "/v1/messages",
                "headers": [("content-type", "application/json")],
                "body_b64": base64.b64encode(payload).decode("ascii"),
            }
        )
        status, resp_body = await asyncio.wait_for(fut, timeout=180)
        if status != 200:
            raise RuntimeError(
                f"Proxy returned HTTP {status}: {resp_body.decode(errors='replace')}"
            )
        return json.loads(resp_body)

    async def _run_rollout(
        self, session_id: str, rollout_id: str, idx: int, job_idx: int
    ) -> _FakeRolloutSummary:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"Reply with just the number {job_idx + idx + 1}."}
        ]
        resp1 = await self.send_chat(session_id, rollout_id, messages)
        text1 = "".join(
            block.get("text", "")
            for block in resp1.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )
        # Hold job 2 between turns until step 0 publishes inflight weights so turn 2
        # exercises an inflight weight update mid-rollout.
        if job_idx == 2:
            await asyncio.wait_for(self.step0_published.wait(), timeout=180)
        messages.append({"role": "assistant", "content": text1 or "1"})
        messages.append({"role": "user", "content": "Now reply with just the word DONE."})
        await self.send_chat(session_id, rollout_id, messages)
        return _FakeRolloutSummary(id=rollout_id, rewards={"reward": 1.0 if idx == 0 else 0.0})

    async def submit_job(self, payload: dict[str, Any], session_id: str) -> _FakeJob:
        self.job_counter += 1
        job_idx = self.job_counter
        job_id = f"job-{job_idx}-{uuid4().hex[:8]}"
        n_attempts = int(payload["n_attempts"])
        job = _FakeJob(job_id=job_id, session_id=session_id, n_attempts=n_attempts)
        self.jobs[job_id] = job

        async def _drive() -> None:
            try:
                rollout_ids = [
                    f"rollout-{job_idx}-{i}-{uuid4().hex[:6]}" for i in range(n_attempts)
                ]
                summaries = await asyncio.gather(
                    *(
                        self._run_rollout(session_id, rid, i, job_idx)
                        for i, rid in enumerate(rollout_ids)
                    )
                )
                # Return summaries in reverse order to exercise reward-to-rollout matching.
                job.rollouts = list(reversed(summaries))
                job.state = "finished"
            except asyncio.CancelledError:
                job.state = "cancelled"
                raise

        job.task = asyncio.create_task(_drive())
        return job


def _make_fake_harbor_module(relay: _InProcessHarborRelay) -> types.ModuleType:
    harbor_mod = types.ModuleType("harbor")

    class _JobsAPI:
        async def submit(
            self, payload: dict[str, Any], *, relay_inference: bool = False, session_id: str
        ) -> _FakeJob:
            assert relay_inference is True
            return await relay.submit_job(payload, session_id)

        async def get(self, job_id: str) -> _FakeJob:
            return relay.jobs[job_id]

        async def cancel(self, job_id: str) -> None:
            job = relay.jobs.get(job_id)
            if job is not None and job.task is not None and not job.task.done():
                job.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await job.task
                job.state = "cancelled"

    class _RolloutsAPI:
        async def list(self, *, job_ids: list[str], page_token: str = "") -> types.SimpleNamespace:
            del page_token
            items: list[_FakeRolloutSummary] = []
            for jid in job_ids:
                items.extend(relay.jobs[jid].rollouts)
            return types.SimpleNamespace(items=items, next_page_token="")

    class AsyncHarbor:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url
            self.jobs = _JobsAPI()
            self.rollouts = _RolloutsAPI()

        async def __aenter__(self) -> AsyncHarbor:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    harbor_mod.AsyncHarbor = AsyncHarbor  # type: ignore[attr-defined]
    return harbor_mod


@pytest.mark.integration
@pytest.mark.asyncio
async def test_harbor_rl_relay_async_stable_reinforce(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("websockets")

    step0_published = asyncio.Event()
    relay = _InProcessHarborRelay(MODEL_NAME, step0_published)
    monkeypatch.setitem(sys.modules, "harbor", _make_fake_harbor_module(relay))

    app = web.Application()
    app.router.add_get("/connect", relay.handle_ws)
    runner = web.AppRunner(app)
    await runner.setup()

    observed_saves: list[tuple[bool | None, str | None]] = []
    observed_fb: list[tuple[str, bool]] = []
    observed_cache_hits: list[int] = []

    orig_fb = tinker.TrainingClient.forward_backward
    orig_save = tinker.TrainingClient.save_weights_and_get_sampling_client
    orig_sample = tinker.SamplingClient.sample

    def spy_fb(
        self: Any,
        data: list[tinker.Datum],
        loss_fn: LossFnType = "cross_entropy",
        *args: Any,
        **kw: Any,
    ) -> Any:
        has_all_spans = all(
            d.model_input_spans is not None and d.loss_fn_input_spans is not None for d in data
        )
        observed_fb.append((loss_fn, has_all_spans))
        return orig_fb(self, data, loss_fn, *args, **kw)

    def spy_save(self: Any, *args: Any, **kwargs: Any) -> Any:
        observed_saves.append((kwargs.get("record_stability_info"), kwargs.get("kind")))
        fut = orig_save(self, *args, **kwargs)
        if len(observed_saves) >= 2:
            loop = asyncio.get_running_loop()
            fut.future().add_done_callback(
                lambda _f: loop.call_soon_threadsafe(step0_published.set)
            )
        return fut

    def spy_sample(self: Any, *args: Any, **kwargs: Any) -> Any:
        fut = orig_sample(self, *args, **kwargs)

        def _record(done_fut: Any) -> None:
            if not done_fut.cancelled() and done_fut.exception() is None:
                observed_cache_hits.append(int(done_fut.result().prompt_cache_hit_tokens))

        fut.future().add_done_callback(_record)
        return fut

    monkeypatch.setattr(tinker.TrainingClient, "forward_backward", spy_fb)
    monkeypatch.setattr(tinker.TrainingClient, "save_weights_and_get_sampling_client", spy_save)
    monkeypatch.setattr(tinker.SamplingClient, "sample", spy_sample)

    log_path = tmp_path / "harbor_rl_smoke"
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    tasks = [
        HarborTask(task_name=f"smoke-task-{i}", instruction=f"Task {i}", task_dir=task_dir)
        for i in range(2)
    ]

    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        cli_config = CLIConfig(
            model_name=MODEL_NAME,
            lora_rank=16,
            max_tokens=16,
            temperature=1.0,
            group_size=2,
            groups_per_batch=1,
            learning_rate=1e-5,
            log_path=str(log_path),
            session_name="smoke-test-harbor-rl-async-stable-reinforce",
            eval_every=0,
            save_every=0,
            harbor_server_url=f"http://127.0.0.1:{port}",
            behavior_if_log_dir_exists="delete",
            sampling_steps_ahead=1,
            max_steps=2,
        )
        await cli_main(cli_config, tasks)
    finally:
        await runner.cleanup()

    # Verify inflight weight publication with stability info and stable_reinforce with provenance.
    assert len(observed_saves) >= 2
    assert all(rec is True and kind == "inflight" for rec, kind in observed_saves)
    assert len(observed_fb) == 2
    assert all(loss_fn == "stable_reinforce" and has_spans for loss_fn, has_spans in observed_fb)

    # Verify metrics.jsonl step accounting and cost estimation.
    metrics_path = log_path / "metrics.jsonl"
    assert metrics_path.exists()
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    train_rows = [row for row in rows if "training_client/step" in row]
    assert [row["training_client/step"] for row in train_rows] == [0, 1]

    step0, step1 = train_rows
    assert step0["env/all/reward/total"] == pytest.approx(0.5)
    assert step1["env/all/reward/total"] == pytest.approx(0.5)
    assert math.isfinite(step0["optim/kl_sample_train_v1"])
    assert math.isfinite(step1["optim/kl_sample_train_v1"])
    assert step1["async/staleness_max"] >= 1

    for row in train_rows:
        assert row["tokens/sampled"] > 0
        assert row["tokens/trained"] > 0
        assert row["tokens/prefill_cached"] >= 0
        assert row["tokens/prefill_uncached"] >= 0
        assert (
            row["tokens/prefill_cached"] + row["tokens/prefill_uncached"]
            == row["env/all/total_ob_tokens"]
        )
        assert row["tokens/prefill_cached"] == row["env/all/total_cached_ob_tokens"]

    final_row = rows[-1]
    assert final_row["tokens/cumulative/prefill_cached"] == sum(observed_cache_hits)
    assert final_row["tokens/cumulative/sampled"] == sum(r["tokens/sampled"] for r in train_rows)
    assert final_row["tokens/cumulative/trained"] == sum(r["tokens/trained"] for r in train_rows)
    assert all(r["cost/step_usd"] > 0 for r in train_rows)
    assert final_row["cost/cumulative_usd"] > 0
    assert final_row["cost/cumulative_usd"] == pytest.approx(
        sum(r["cost/step_usd"] for r in train_rows)
    )
    assert final_row["cost/cumulative_usd"] < 0.1
