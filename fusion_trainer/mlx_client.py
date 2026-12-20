"""HTTP client for fusion-mlx fine-tune API.

Fusion-Trainer is a pure computation layer. It never imports mlx-lm /
mlx-vlm directly — all training is delegated to fusion-mlx's HTTP API
at /admin/api/fine-tune/* (admin router, loopback-only by default).

Importers/callers:
  - fusion_trainer.sft.trainer uses MLXFineTuneClient to submit jobs
  - fusion_trainer.rlsl.engine adapters (GRPO reward) use it for adapter serving

Affected API:
  POST   /admin/api/fine-tune/jobs                — create training job
  GET    /admin/api/fine-tune/jobs/{id}           — poll job status
  GET    /admin/api/fine-tune/jobs/{id}/stream    — SSE progress stream
  POST   /admin/api/fine-tune/jobs/{id}/cancel    — cancel job
  POST   /admin/api/fine-tune/dpo/jobs            — create DPO job (#399)
  POST   /admin/api/fine-tune/orpo/jobs           — create ORPO job (#399)
  GET    /admin/api/fine-tune/dpo/jobs/{id}       — poll DPO/ORPO job (#399)
  POST   /admin/api/fine-tune/reward/jobs         — create reward-model job (#424)
  GET    /admin/api/fine-tune/reward/jobs/{id}    — poll reward job (#424)
  POST   /admin/api/fine-tune/reward/score        — score completions with RM adapter (#431)
  POST   /admin/api/fine-tune/vlm/jobs            — create VLM (vision-lang) fine-tune job (#797/#800)
  GET    /admin/api/fine-tune/vlm/jobs/{id}       — poll VLM job (#797/#800)
  POST   /admin/api/fine-tune/voice/jobs          — create voice (TTS voice-pack) fine-tune job (#1336)
  GET    /admin/api/fine-tune/voice/jobs/{id}     — poll voice job (#1336)
  GET    /admin/api/fine-tune/voice/backends      — voice backends + trained voices (#1336)
  GET    /admin/api/fine-tune/adapters            — list saved adapters
  POST   /admin/api/fine-tune/adapters/{model}/{name}/serve — serve adapter

Data schemas: see FineTuneJob status dict from fusion-mlx
(fusion_mlx.training.service.FineTuneJob.to_dict).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fusion_core.config import resolve_api_key

from .config import validate_service_url
from .lease import acquire_job_lease

logger = logging.getLogger(__name__)


def _adapter_weights_digest(adapter_path: str) -> str:
    # Stream-hash the adapter weights file (same bytes fusion-mlx#2018
    # verifies server-side). Canonical helper lives in
    # fusion_trainer.joint.state; duplicated here so the transport module
    # does not import the joint package.
    weights = Path(adapter_path) / "adapters.safetensors"
    if not weights.is_file():
        raise MLXFineTuneError(f"adapter has no adapters.safetensors: {weights}")
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


JOBS_PATH = "/admin/api/fine-tune/jobs"
GRPO_JOBS_PATH = "/admin/api/fine-tune/grpo/jobs"
DPO_JOBS_PATH = "/admin/api/fine-tune/dpo/jobs"
ORPO_JOBS_PATH = "/admin/api/fine-tune/orpo/jobs"
REWARD_JOBS_PATH = "/admin/api/fine-tune/reward/jobs"
REWARD_SCORE_PATH = "/admin/api/fine-tune/reward/score"
VLM_JOBS_PATH = "/admin/api/fine-tune/vlm/jobs"
VOICE_JOBS_PATH = "/admin/api/fine-tune/voice/jobs"
VOICE_BACKENDS_PATH = "/admin/api/fine-tune/voice/backends"
ADAPTERS_PATH = "/admin/api/fine-tune/adapters"
MERGE_ADAPTER_PATH = "/v1/merge-adapter"
# #104: merge_adapter is synchronous and a real merge takes minutes — the
# 30s pooled-client default times out mid-merge. FUSION_TRAINER_MERGE_TIMEOUT
# (seconds) overrides; 0/negative falls back to the client default.
MERGE_CALL_TIMEOUT = 1800.0


class MLXFineTuneError(RuntimeError):
    # #65: status_code carries the HTTP status when the error came from a
    # non-2xx response (None for transport/timeout/JSON errors). wait_for_*_job
    # uses it to distinguish "job gone" (404 — engine restarted and dropped
    # the persisted job) from a transient poll failure that should keep
    # retrying until the deadline.
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


POLL_MAX_CONSECUTIVE_FAILURES_DEFAULT = 150  # ~5 min at the 2s default interval


def _poll_failure_limit() -> int:
    raw = os.environ.get("FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES", "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            logger.warning(
                "FUSION_TRAINER_POLL_MAX_CONSECUTIVE_FAILURES %r not a positive "
                "int — using default %d",
                raw,
                POLL_MAX_CONSECUTIVE_FAILURES_DEFAULT,
            )
    return POLL_MAX_CONSECUTIVE_FAILURES_DEFAULT


class _PollFailureGuard:
    # A1 companion: transient poll failures keep retrying, but an engine that
    # stays unreachable must fail the wait instead of zombie-polling to the
    # 24h deadline (observed live: engine jetsam-killed mid-GRPO, trainer
    # logged 502s forever). One guard per wait loop; resets on any success.
    def __init__(self, label: str):
        self.label = label
        self.count = 0

    def note_success(self) -> None:
        self.count = 0

    def note_failure(self, exc: Exception) -> None:
        self.count += 1
        limit = _poll_failure_limit()
        if self.count >= limit:
            raise MLXFineTuneError(
                f"{self.label}: {self.count} consecutive poll failures "
                f"(limit {limit}) — engine unreachable, aborting wait: {exc}"
            )
        logger.warning(
            "%s poll failed, continuing (%d/%d): %s",
            self.label,
            self.count,
            limit,
            exc,
        )


class _JobEventCursor:
    # fusion-mlx job dicts carry no `events` array (progress streams via SSE;
    # to_dict exposes only the latest `progress` snapshot). Collect new
    # events from the polled `events` array when present (older engines and
    # test fakes), else synthesize one train_loss event per advanced step
    # from the `progress` snapshot so run records still get per-step metrics.
    def __init__(self):
        self.last_seen = 0

    def collect(self, job: dict) -> list[dict]:
        events = job.get("events") or []
        if events:
            new = events[self.last_seen :]
            self.last_seen = len(events)
            return new
        prog = job.get("progress") or {}
        step = prog.get("step")
        if (
            isinstance(step, (int, float))
            and int(step) > self.last_seen
            and prog.get("train_loss") is not None
        ):
            self.last_seen = int(step)
            return [{"type": "train_loss", **prog}]
        return []


class MLXFineTuneClient:
    """Thin HTTP wrapper around fusion-mlx's fine-tune admin API.

    Loopback requests with skip_api_key_verification need no auth. For
    non-loopback or locked-down servers, set FUSION_MLX_ADMIN_TOKEN.
    """

    def __init__(
        self,
        port: int,
        base_url: str = "http://localhost",
        admin_token: str = "",
        timeout: float = 30.0,
        source: str = "",
    ):
        self._base = f"{validate_service_url(base_url, field_name='base_url')}:{port}"
        # #80: single-point resolution via fusion_core.config — env
        # FUSION_MLX_ADMIN_TOKEN first, then ~/.fusion-mlx/settings.json
        # auth.api_key (same fallback trainer-bridge.sh always did by hand).
        token = admin_token or resolve_api_key(env_var="FUSION_MLX_ADMIN_TOKEN")
        self._headers = {"X-Fusion-Route": "admin"}
        # Model-management endpoints (merge/serve/load) are gated on
        # X-Fusion-Source: model-hub (fusion-mlx auth.py:531). A host that
        # manages models on the user's behalf declares itself here; the
        # gateway deliberately does not fabricate it (fusion-gateway#721).
        # Default model-hub unconditionally (#100): the header is only
        # consulted for model-management routes, and FUSION_MLX_SOURCE
        # overrides for hosts that need a different declaration.
        source = source or os.environ.get("FUSION_MLX_SOURCE", "") or "model-hub"
        if source:
            self._headers["X-Fusion-Source"] = source
        if token:
            self._headers["Authorization"] = f"Bearer {token}"
        self._timeout = timeout
        # fusion-mlx#2018: last base model confirmed resident via
        # verify_model_loaded; adapter identity verification needs a base
        # to key the verified load against.
        self._verified_model_id = ""
        # A1: a shared, pooled client instead of a fresh connection per call.
        # Connection reuse cuts handshake overhead across the long poll loops;
        # the pool also bounds resource use. Transport-level retry is handled
        # per-call (see _poll_get) so transient blips don't kill hour-long runs.
        self._http = httpx.Client(headers=self._headers, timeout=self._timeout)
        logger.info(
            "MLXFineTuneClient init base=%s auth=%s",
            self._base,
            "token" if self._headers else "none",
        )

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._http.close()

    def __del__(self):
        self.close()

    # A8: unified request wrapper. Every HTTP egress now goes through the
    # pooled self._http client (not module-level httpx.get/post), retries
    # transient network errors + 5xx with exponential backoff, raises a single
    # MLXFineTuneError type (never a raw httpx.HTTPStatusError/TransportError
    # — the old mix let raw exceptions escape wait_for_*_job's
    # `except MLXFineTuneError` and kill multi-hour runs), and guards
    # resp.json() against non-JSON bodies (gateway HTML). tolerate_status lets
    # cancel_*_job treat a 404 (job already gone) as success so L3 zombie
    # cleanup isn't aborted by one missing job.
    def _request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        params: Any = None,
        max_retries: int = 5,
        tolerate_status: tuple[int, ...] = (),
        timeout: float | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        backoff = 1.0
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                # per-call timeout overrides the pooled client default (#104);
                # httpx's request(timeout=None) would disable timeouts entirely,
                # so fall back to the client default sentinel instead.
                resp = self._http.request(
                    method,
                    url,
                    json=json_body,
                    params=params,
                    timeout=(
                        timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT
                    ),
                )
            except (httpx.TransportError, httpx.RequestError) as exc:
                last_exc = exc
                logger.warning(
                    "%s %s transient error (attempt %d/%d): %s",
                    method,
                    url,
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    time.sleep(min(backoff, 30.0))
                    backoff *= 2
                    continue
                raise MLXFineTuneError(
                    f"{method} {url} failed after {max_retries} retries: {exc}"
                ) from exc
            if resp.status_code in tolerate_status:
                logger.info("%s %s tolerated status %d", method, url, resp.status_code)
                return {}
            if resp.status_code >= 500:
                last_exc = MLXFineTuneError(f"{resp.status_code} {resp.text[:200]}")
                logger.warning(
                    "%s %s server error %d (attempt %d/%d)",
                    method,
                    url,
                    resp.status_code,
                    attempt,
                    max_retries,
                )
                if attempt < max_retries:
                    time.sleep(min(backoff, 30.0))
                    backoff *= 2
                    continue
                raise MLXFineTuneError(
                    f"{method} {url} returned {resp.status_code} after {max_retries} retries",
                    status_code=resp.status_code,
                )
            if resp.status_code >= 400:
                raise MLXFineTuneError(
                    f"{method} {url} failed {resp.status_code}: {resp.text}",
                    status_code=resp.status_code,
                )
            return self._parse_json(resp, method, url)
        raise MLXFineTuneError(f"{method} {url} exhausted retries: {last_exc}")

    @staticmethod
    def _parse_json(resp: httpx.Response, method: str, url: str) -> Any:
        # A8: guard JSON decode — fusion-gateway / a proxy can return HTML on
        # error, which made the old resp.json() raise a raw JSONDecodeError
        # outside any MLXFineTuneError wrapper.
        try:
            return resp.json()
        except (ValueError, json.JSONDecodeError) as exc:
            body_preview = resp.text[:200] if resp.text else "(empty)"
            raise MLXFineTuneError(
                f"{method} {url} returned non-JSON body "
                f"(status {resp.status_code}): {body_preview}"
            ) from exc

    # A1/A8: poll getter — now a thin wrapper over _request (GET, retried).
    # Kept as a named method because callers (wait_for_*_job) expect it and
    # tests patch it; the retry/JSON-guard logic lives once in _request.
    def _poll_get(self, url: str, max_retries: int = 5) -> dict[str, Any]:
        result = self._request("GET", url, max_retries=max_retries)
        if isinstance(result, dict):
            return result
        # A8: a poll unexpectedly returned a list — surface as a contract
        # error rather than letting callers .get() on a list.
        raise MLXFineTuneError(
            f"poll get {url} returned a list, expected a job dict: {result!r}"
        )

    @staticmethod
    def _raise_if_job_lost(job_id: str, exc: MLXFineTuneError, api: str = "") -> None:
        # #65: a 404 on the poll path means the job no longer exists —
        # fusion-mlx restarted (memory-pressure fatal_exit / operator restart)
        # and its persisted-jobs recovery dropped it. Retrying until the
        # 24h deadline is zombie polling; fail NOW so the caller can report
        # an interrupted run and offer checkpoint resume. Transport errors
        # and 5xx keep the A1 continue-and-retry semantics.
        if getattr(exc, "status_code", None) == 404:
            logger.error(
                "wait_for%s_job %s: job no longer exists (404) — fusion-mlx "
                "likely restarted and dropped the job. Treating run as "
                "interrupted; resume from the latest checkpoint instead of "
                "restarting from step 0 (fusion-mlx #1182 init_adapter_path).",
                api,
                job_id,
            )
            raise exc

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        # A8 note: health is a liveness probe (info/Settings panel), NOT a
        # training poll — it must fail FAST so an unreachable fusion-mlx flips
        # mlx_alive=False in seconds, not after 5 retried backoffs (~45s). One
        # attempt, no retry; the caller (info/RunManager) catches the error.
        result = self._request("GET", f"{self._base}/v1/models", max_retries=1)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("health returned non-dict")

    def list_models(self) -> dict[str, Any]:
        return self.health()

    def verify_model_loaded(self, model_id: str) -> bool:
        result = self._request("GET", f"{self._base}/props", max_retries=1)
        loaded_models = result.get("loaded_models")
        if not isinstance(loaded_models, list):
            raise MLXFineTuneError("props did not return loaded model identities")
        if (
            model_id not in loaded_models
            and model_id.replace("/", "--") not in loaded_models
        ):
            raise MLXFineTuneError(f"requested base model is not loaded: {model_id}")
        self._verified_model_id = model_id
        logger.info("Verified loaded model %s", model_id)
        return True

    def verify_adapter_execution_identity(
        self,
        adapter_path: str,
        expected_sha256: str,
        base_model_id: str = "",
    ) -> dict[str, Any]:
        """Verify adapter bytes at the execution boundary (fusion-mlx#2018).

        Posts a verified adapter load against the resident base: fusion-mlx
        hashes the adapter bytes and refuses on digest mismatch, active
        leases, or a stale resident. A 404 means the server predates
        fusion-mlx#2018 and cannot prove content identity — fail closed.
        """
        base = base_model_id or self._verified_model_id
        if not base:
            raise MLXFineTuneError(
                "adapter execution identity verification requires a verified "
                "base model; call verify_model_loaded first"
            )
        result = self._request(
            "POST",
            f"{self._base}/admin/api/adapters/load",
            json_body={
                "base_model_id": base,
                "adapter_path": adapter_path,
                "expected_adapter_sha256": expected_sha256,
                "reload": True,
            },
        )
        identity = (
            result.get("execution_identity") if isinstance(result, dict) else None
        )
        if not isinstance(identity, dict):
            raise MLXFineTuneError(
                "verified adapter load returned no execution identity"
            )
        served = identity.get("adapter_sha256")
        if served != expected_sha256:
            raise MLXFineTuneError(
                f"verified adapter identity digest {served!r} does not match "
                f"expected {expected_sha256!r}",
                status_code=409,
            )
        logger.info(
            "Verified adapter execution identity path=%s sha256=%s base=%s",
            adapter_path,
            expected_sha256,
            base,
        )
        return {
            "adapter_path": adapter_path,
            "adapter_weight_sha256": expected_sha256,
            "verified": True,
            "execution_identity": identity,
        }

    def list_finetunable_models(self) -> list[dict[str, Any]]:
        # A8 note: read probe — fail fast (one attempt), no retried backoff.
        result = self._request(
            "GET",
            f"{self._base}{JOBS_PATH.replace('/jobs', '/models')}",
            max_retries=1,
        )
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_finetunable_models returned non-list")

    def chat_completions(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        *,
        n: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 512,
        timeout: float = 120.0,
        adapter_path: str = "",
    ) -> list[str]:
        """Sample completions via fusion-mlx /v1/chat/completions.

        P0-4 (round-3 audit): GRPO on-policy sampling now routes through the
        unified _request wrapper (pooled client + retry/backoff + JSON guard +
        single MLXFineTuneError) instead of a raw httpx.post that swallowed
        every error into `return []` — producing a zero-training fake
        "completed". A failed sample now raises MLXFineTuneError so the caller
        can fail visibly rather than silently degrade to no training.

        Returns the list of non-empty completion strings (one per choice).
        """
        completions, usage = self._chat_completions_raw(
            model_id,
            messages,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout=timeout,
            adapter_path=adapter_path,
        )
        return completions

    def score(
        self,
        model_id: str,
        prompt: str,
        completion: str,
        *,
        timeout: float = 120.0,
        adapter_path: str = "",
    ) -> dict[str, Any]:
        """Teacher-forced scoring via fusion-mlx /v1/score (upstream #1779).

        Returns {"logprob", "token_count", "per_token"}: per-token logprobs of
        `completion` conditioned on `prompt` under the loaded model. Raw
        tokenizer encode on both spans, NO chat template — the caller owns any
        templating. Deterministic for repeated identical inputs (standalone
        forward outside the scheduler batch).
        """
        result = self._request(
            "POST",
            f"{self._base}/v1/score",
            json_body={"model": model_id, "prompt": prompt, "completion": completion},
            timeout=timeout,
        )
        if not isinstance(result, dict) or "per_token" not in result:
            raise MLXFineTuneError(
                f"/v1/score returned unexpected payload for {model_id}"
            )
        logger.info(
            "score model=%s tokens=%d logprob=%.4f",
            model_id,
            result.get("token_count", 0),
            result.get("logprob", 0.0),
        )
        return result

    def chat_completions_with_usage(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        *,
        n: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 512,
        timeout: float = 120.0,
        adapter_path: str = "",
    ) -> tuple[list[str], dict[str, Any]]:
        """chat_completions plus the raw usage dict (completion_tokens et al).

        P2-5: the GRPO rollout throughput headline is tok/s, and samples/s
        alone hides response-length variance. Same request/retry path as
        chat_completions; usage is {} when the server omits it.
        """
        return self._chat_completions_raw(
            model_id,
            messages,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout=timeout,
            adapter_path=adapter_path,
        )

    def _chat_completions_raw(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        *,
        n: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 512,
        timeout: float = 120.0,
        adapter_path: str = "",
    ) -> tuple[list[str], dict[str, Any]]:
        body = {
            "model": model_id,
            "messages": messages,
            "n": n,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        if adapter_path:
            body["adapters"] = adapter_path
            # fusion-mlx#2018 defense in depth: pin the adapter content
            # digest on the call itself via the flat expected_* fields
            # (the nested execution_identity key is response-only). A
            # #2024-era server 409s if the resident bytes differ; older
            # servers drop the extra field, so the pre-execution verifier
            # gate stays the primary control.
            body["expected_adapter_sha256"] = _adapter_weights_digest(adapter_path)
        # Sampling is a single user-facing call (not a long poll), but a
        # transient 5xx should still retry a couple times before failing the
        # GRPO iteration. max_retries=3 balances responsiveness vs resilience.
        result = self._request(
            "POST",
            f"{self._base}/v1/chat/completions",
            json_body=body,
            max_retries=3,
            timeout=timeout,
        )
        if not isinstance(result, dict):
            raise MLXFineTuneError(f"chat/completions returned non-dict: {result!r}")
        choices = result.get("choices", [])
        out: list[str] = []
        for ch in choices:
            if isinstance(ch, dict):
                content = (ch.get("message") or {}).get("content", "")
                if content:
                    out.append(str(content))
        usage = result.get("usage")
        return out, usage if isinstance(usage, dict) else {}

    # ------------------------------------------------------------------    # Job lifecycle
    # ------------------------------------------------------------------

    def create_job(
        self,
        model_id: str,
        dataset: str,
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
    ) -> dict[str, Any]:
        body = {
            "model_id": model_id,
            "dataset": dataset,
            "adapter_name": adapter_name,
            "config": config or {},
        }
        logger.info(
            "Creating fine-tune job model=%s dataset=%s adapter=%s",
            model_id,
            dataset,
            adapter_name or "(auto)",
        )
        result = self._request("POST", f"{self._base}{JOBS_PATH}", json_body=body)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("create_job returned non-dict")

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._poll_get(f"{self._base}{JOBS_PATH}/{job_id}")

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        # A8: tolerate 404 — job already gone (e.g. L3 zombie cleanup after a
        # restart where fusion-mlx evicted the job). The old raise_for_status
        # let a 404 abort the whole _load_existing_runs sweep.
        result = self._request(
            "POST",
            f"{self._base}{JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_jobs returned non-list")

    def wait_for_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        """Block until job reaches a terminal state, emitting progress.

        on_progress(job_dict, new_events) is called after each poll.
        is_canceled() -> bool, checked each poll; True raises MLXFineTuneError
        (P1-3: so stop_run interrupts a multi-hour wait instead of blocking
        until the 86400s timeout). Returns the final job dict. Raises
        MLXFineTuneError on failure or timeout.

        P3-3 (round-3 audit): the new-events slice assumes fusion-mlx's job
        ``events`` list is append-only and monotonically growing across polls
        (events[last_seen:] where last_seen = prior len). If fusion-mlx ever
        truncates, re-orders, or resets the events array mid-job, this slice
        would miss or replay events. Upstream contract: events are append-only
        for the lifetime of a job. If that changes, switch to an event-id
        cursor instead of a positional index.
        """
        deadline = time.monotonic() + timeout
        last_seen = 0
        cursor = _JobEventCursor()
        guard = _PollFailureGuard("wait_for_job")
        # Memory-lease co-tenancy (flywheel step 1): env-gated. The guard
        # heartbeats once per poll and PREEMPT cancels the upstream job via
        # the callback before raising. Best-effort: acquire failure = run
        # continues without a lease (the engine stays the memory authority).
        lease = acquire_job_lease(job_id, self._base)
        try:
            while time.monotonic() < deadline:
                # A1: a poll failure after retries must not kill the whole run —
                # the job may still be healthy upstream. Keep polling until the
                # real timeout; only a genuinely terminal job status (or deadline)
                # ends the wait.
                try:
                    job = self.get_job(job_id)
                except MLXFineTuneError as exc:
                    self._raise_if_job_lost(job_id, exc)
                    guard.note_failure(exc)
                    time.sleep(poll_interval)
                    continue
                guard.note_success()
                new_events = cursor.collect(job)
                if new_events and on_progress is not None:
                    on_progress(job, new_events)
                status = job.get("status", "")
                if status in ("completed", "failed", "cancelled"):
                    return job
                # P1-3 (round-3 audit): honor a cancel flag between polls so
                # stop_run / Ctrl-C interrupts the wait promptly.
                if is_canceled is not None and is_canceled():
                    logger.info("wait_for_job %s interrupted by cancel", job_id)
                    raise MLXFineTuneError(f"job {job_id} cancelled by user")
                if lease is not None:
                    step = int(job.get("step") or last_seen or 0)
                    lease.poll_gate(
                        step,
                        on_preempt=lambda: self.cancel_job(job_id),
                    )
                time.sleep(poll_interval)
        finally:
            if lease is not None:
                lease.release()
        raise MLXFineTuneError(f"job {job_id} timed out after {timeout}s")

    # ------------------------------------------------------------------
    # VLM job lifecycle (fusion-mlx #797/#800: /admin/api/fine-tune/vlm/jobs —
    # vision-language SFT/LoRA over HTTP, drives mlx_vlm.trainer. Parallel to
    # the text SFT path; same job lifecycle, different config field names and
    # a dataset that is a HF dataset id or local images+jsonl dir (NOT the
    # staged chat-messages jsonl). Blocks fusion-trainer #55.)
    # ------------------------------------------------------------------

    def create_vlm_job(
        self,
        model_id: str,
        dataset: str,
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
    ) -> dict[str, Any]:
        body = {
            "model_id": model_id,
            "dataset": dataset,
            "adapter_name": adapter_name,
            "config": config or {},
        }
        logger.info(
            "Creating VLM fine-tune job model=%s dataset=%s adapter=%s",
            model_id,
            dataset,
            adapter_name or "(auto)",
        )
        result = self._request("POST", f"{self._base}{VLM_JOBS_PATH}", json_body=body)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("create_vlm_job returned non-dict")

    def get_vlm_job(self, job_id: str) -> dict[str, Any]:
        return self._poll_get(f"{self._base}{VLM_JOBS_PATH}/{job_id}")

    def cancel_vlm_job(self, job_id: str) -> dict[str, Any]:
        # A8: tolerate 404 — job already gone (mirrors cancel_job).
        result = self._request(
            "POST",
            f"{self._base}{VLM_JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_vlm_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{VLM_JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_vlm_jobs returned non-list")

    def wait_for_vlm_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        # Poll VLM job to terminal state. Same append-only events contract as
        # text SFT (see wait_for_job). A1 retry-on-poll-failure + P1-3 cancel
        # honored — only the poll path differs.
        deadline = time.monotonic() + timeout
        last_seen = 0
        cursor = _JobEventCursor()
        guard = _PollFailureGuard("wait_for_vlm_job")
        lease = acquire_job_lease(job_id, self._base)
        try:
            while time.monotonic() < deadline:
                try:
                    job = self.get_vlm_job(job_id)
                except MLXFineTuneError as exc:
                    self._raise_if_job_lost(job_id, exc, api="_vlm")
                    guard.note_failure(exc)
                    time.sleep(poll_interval)
                    continue
                guard.note_success()
                new_events = cursor.collect(job)
                if new_events and on_progress is not None:
                    on_progress(job, new_events)
                status = job.get("status", "")
                if status in ("completed", "failed", "cancelled"):
                    return job
                if is_canceled is not None and is_canceled():
                    logger.info("wait_for_vlm_job %s interrupted by cancel", job_id)
                    raise MLXFineTuneError(f"vlm job {job_id} cancelled by user")
                if lease is not None:
                    step = int(job.get("step") or last_seen or 0)
                    lease.poll_gate(
                        step,
                        on_preempt=lambda: self.cancel_vlm_job(job_id),
                    )
                time.sleep(poll_interval)
        finally:
            if lease is not None:
                lease.release()
        raise MLXFineTuneError(f"vlm job {job_id} timed out after {timeout}s")

    # ------------------------------------------------------------------
    # GRPO job lifecycle (fusion-mlx #363 Phase 2: /api/fine-tune/grpo/jobs)
    # ------------------------------------------------------------------

    def create_grpo_job(
        self,
        model_id: str,
        prompts: list[str],
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
    ) -> dict[str, Any]:
        """Create a real GRPO training job (policy-gradient, not RFT).

        fusion-mlx runs the GRPO loop server-side and scores rewards via an
        HTTP callback to config['reward_endpoint'] (POST {prompt, completions}
        -> {rewards}). Returns the GRPOJob dict.
        """
        body = {
            "model_id": model_id,
            "prompts": prompts,
            "adapter_name": adapter_name,
            "config": config or {},
        }
        logger.info(
            "Creating GRPO job model=%s prompts=%d adapter=%s",
            model_id,
            len(prompts),
            adapter_name or "(auto)",
        )
        result = self._request("POST", f"{self._base}{GRPO_JOBS_PATH}", json_body=body)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("create_grpo_job returned non-dict")

    def get_grpo_job(self, job_id: str) -> dict[str, Any]:
        return self._poll_get(f"{self._base}{GRPO_JOBS_PATH}/{job_id}")

    def cancel_grpo_job(self, job_id: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            f"{self._base}{GRPO_JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_grpo_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{GRPO_JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_grpo_jobs returned non-list")

    def wait_for_grpo_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        """Block until a GRPO job reaches a terminal state, emitting progress."""
        deadline = time.monotonic() + timeout
        last_seen = 0
        cursor = _JobEventCursor()
        guard = _PollFailureGuard("wait_for_grpo_job")
        while time.monotonic() < deadline:
            # A1: keep polling past transient poll failures (see wait_for_job).
            try:
                job = self.get_grpo_job(job_id)
            except MLXFineTuneError as exc:
                self._raise_if_job_lost(job_id, exc, api="_grpo")
                guard.note_failure(exc)
                time.sleep(poll_interval)
                continue
            guard.note_success()
            new_events = cursor.collect(job)
            if new_events and on_progress is not None:
                on_progress(job, new_events)
            status = job.get("status", "")
            if status in ("completed", "failed", "cancelled"):
                return job
            # P1-3 (round-3 audit): honor cancel between polls.
            if is_canceled is not None and is_canceled():
                logger.info("wait_for_grpo_job %s interrupted by cancel", job_id)
                raise MLXFineTuneError(f"grpo job {job_id} cancelled by user")
            time.sleep(poll_interval)
        raise MLXFineTuneError(f"grpo job {job_id} timed out after {timeout}s")

    # ------------------------------------------------------------------
    # DPO/ORPO job lifecycle (fusion-mlx #399: /admin/api/fine-tune/dpo|orpo/jobs)
    # ------------------------------------------------------------------

    def create_dpo_job(
        self,
        model_id: str,
        preference_pairs: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
        method: str = "dpo",
    ) -> dict[str, Any]:
        # method in {"dpo","orpo"}: pick the endpoint. fusion-mlx routing forces
        # config.method to match the endpoint.
        path = DPO_JOBS_PATH if method == "dpo" else ORPO_JOBS_PATH
        body = {
            "model_id": model_id,
            "preference_pairs": preference_pairs,
            "adapter_name": adapter_name,
            "config": config or {},
        }
        logger.info(
            "Creating %s job model=%s pairs=%d adapter=%s",
            method.upper(),
            model_id,
            len(preference_pairs),
            adapter_name or "(auto)",
        )
        result = self._request("POST", f"{self._base}{path}", json_body=body)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError(f"create_{method}_job returned non-dict")

    def create_orpo_job(
        self,
        model_id: str,
        preference_pairs: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
    ) -> dict[str, Any]:
        return self.create_dpo_job(
            model_id=model_id,
            preference_pairs=preference_pairs,
            config=config,
            adapter_name=adapter_name,
            method="orpo",
        )

    def get_dpo_job(self, job_id: str) -> dict[str, Any]:
        # DPO and ORPO share the /dpo/jobs/{id} status endpoint
        # (fusion-mlx route: GET /dpo/jobs/{id}).
        return self._poll_get(f"{self._base}{DPO_JOBS_PATH}/{job_id}")

    def cancel_dpo_job(self, job_id: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            f"{self._base}{DPO_JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_dpo_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{DPO_JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_dpo_jobs returned non-list")

    def wait_for_dpo_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        # Poll a DPO/ORPO job to terminal state. Event stream follows the SFT/GRPO pattern.
        deadline = time.monotonic() + timeout
        last_seen = 0
        cursor = _JobEventCursor()
        guard = _PollFailureGuard("wait_for_dpo_job")
        while time.monotonic() < deadline:
            # A1: keep polling past transient poll failures (see wait_for_job).
            try:
                job = self.get_dpo_job(job_id)
            except MLXFineTuneError as exc:
                self._raise_if_job_lost(job_id, exc, api="_dpo")
                guard.note_failure(exc)
                time.sleep(poll_interval)
                continue
            guard.note_success()
            new_events = cursor.collect(job)
            if new_events and on_progress is not None:
                on_progress(job, new_events)
            status = job.get("status", "")
            if status in ("completed", "failed", "cancelled"):
                return job
            # P1-3 (round-3 audit): honor cancel between polls.
            if is_canceled is not None and is_canceled():
                logger.info("wait_for_dpo_job %s interrupted by cancel", job_id)
                raise MLXFineTuneError(f"dpo job {job_id} cancelled by user")
            time.sleep(poll_interval)
        raise MLXFineTuneError(f"dpo job {job_id} timed out after {timeout}s")

    # ------------------------------------------------------------------
    # Reward-model job lifecycle (fusion-mlx #424:
    # /admin/api/fine-tune/reward/jobs — Bradley-Terry value-head training)
    # ------------------------------------------------------------------

    def create_reward_job(
        self,
        model_id: str,
        preference_pairs: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
        adapter_name: str = "",
    ) -> dict[str, Any]:
        # Train a scalar reward head so chosen scores above rejected (Bradley-Terry).
        # Each preference_pairs entry has prompt/chosen/rejected. No reference model.
        body = {
            "model_id": model_id,
            "preference_pairs": preference_pairs,
            "adapter_name": adapter_name,
            "config": config or {},
        }
        logger.info(
            "Creating REWARD job model=%s pairs=%d adapter=%s",
            model_id,
            len(preference_pairs),
            adapter_name or "(auto)",
        )
        result = self._request(
            "POST", f"{self._base}{REWARD_JOBS_PATH}", json_body=body
        )
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("create_reward_job returned non-dict")

    def get_reward_job(self, job_id: str) -> dict[str, Any]:
        return self._poll_get(f"{self._base}{REWARD_JOBS_PATH}/{job_id}")

    def cancel_reward_job(self, job_id: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            f"{self._base}{REWARD_JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_reward_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{REWARD_JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_reward_jobs returned non-list")

    def wait_for_reward_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        # Poll a reward job to terminal state. progress includes loss/reward_margin/acc_chosen.
        deadline = time.monotonic() + timeout
        last_seen = 0
        cursor = _JobEventCursor()
        guard = _PollFailureGuard("wait_for_reward_job")
        while time.monotonic() < deadline:
            # A1: keep polling past transient poll failures (see wait_for_job).
            try:
                job = self.get_reward_job(job_id)
            except MLXFineTuneError as exc:
                self._raise_if_job_lost(job_id, exc, api="_reward")
                guard.note_failure(exc)
                time.sleep(poll_interval)
                continue
            guard.note_success()
            new_events = cursor.collect(job)
            if new_events and on_progress is not None:
                on_progress(job, new_events)
            status = job.get("status", "")
            if status in ("completed", "failed", "cancelled"):
                return job
            # P1-3 (round-3 audit): honor cancel between polls.
            if is_canceled is not None and is_canceled():
                logger.info("wait_for_reward_job %s interrupted by cancel", job_id)
                raise MLXFineTuneError(f"reward job {job_id} cancelled by user")
            time.sleep(poll_interval)
        raise MLXFineTuneError(f"reward job {job_id} timed out after {timeout}s")

    def score_reward(
        self,
        model_id: str,
        adapter_name: str,
        prompt: str,
        completions: list[str],
    ) -> dict[str, Any]:
        # fusion-mlx #431: score (prompt, completions) with a trained RM adapter.
        # POST /admin/api/fine-tune/reward/score -> {rewards, model_id, adapter_name}.
        # The upstream endpoint requires model_id/adapter_name (body or query),
        # non-empty prompt, non-empty completions list; missing adapter -> 404,
        # non-RM model -> 400.
        body = {
            "model_id": model_id,
            "adapter_name": adapter_name,
            "prompt": prompt,
            "completions": completions,
        }
        logger.info(
            "Scoring reward model=%s adapter=%s n_completions=%d",
            model_id,
            adapter_name,
            len(completions),
        )
        result = self._request(
            "POST", f"{self._base}{REWARD_SCORE_PATH}", json_body=body
        )
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("score_reward returned non-dict")

    # ------------------------------------------------------------------
    # Voice fine-tune job lifecycle (fusion-mlx #1336:
    # /admin/api/fine-tune/voice/jobs — Kokoro voice-pack training, SPSA.
    # Same submit -> poll -> cancel contract as SFT/DPO; the trained
    # package is served as a voice_ref on POST /v1/audio/speech.)
    # ------------------------------------------------------------------

    def create_voice_job(
        self,
        model_id: str,
        dataset_dir: str,
        voice_id: str = "",
        tenant_id: str = "default",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model_id": model_id,
            "dataset_dir": dataset_dir,
            "voice_id": voice_id,
            "tenant_id": tenant_id,
            "config": config or {},
        }
        logger.info(
            "Creating VOICE job model=%s dataset=%s voice=%s tenant=%s",
            model_id,
            dataset_dir,
            voice_id or "(auto)",
            tenant_id,
        )
        result = self._request("POST", f"{self._base}{VOICE_JOBS_PATH}", json_body=body)
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("create_voice_job returned non-dict")

    def get_voice_job(self, job_id: str) -> dict[str, Any]:
        return self._poll_get(f"{self._base}{VOICE_JOBS_PATH}/{job_id}")

    def cancel_voice_job(self, job_id: str) -> dict[str, Any]:
        # A8: tolerate 404 — job already gone (mirrors cancel_job).
        result = self._request(
            "POST",
            f"{self._base}{VOICE_JOBS_PATH}/{job_id}/cancel",
            tolerate_status=(404,),
        )
        if isinstance(result, dict):
            return result
        return {}

    def list_voice_jobs(self) -> list[dict[str, Any]]:
        result = self._request("GET", f"{self._base}{VOICE_JOBS_PATH}")
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_voice_jobs returned non-list")

    def list_voice_backends(self) -> dict[str, Any]:
        result = self._request("GET", f"{self._base}{VOICE_BACKENDS_PATH}")
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("list_voice_backends returned non-dict")

    def wait_for_voice_job(
        self,
        job_id: str,
        on_progress=None,
        poll_interval: float = 2.0,
        timeout: float = 86400.0,
        is_canceled=None,
    ) -> dict[str, Any]:
        # Poll a voice job to terminal. The upstream job dict carries no
        # `events` array (progress streams via SSE /stream), so on_progress
        # stays quiet on this path — kept for contract symmetry with the
        # other wait_for_* loops.
        deadline = time.monotonic() + timeout
        guard = _PollFailureGuard("wait_for_voice_job")
        while time.monotonic() < deadline:
            # A1: keep polling past transient poll failures (see wait_for_job).
            try:
                job = self.get_voice_job(job_id)
            except MLXFineTuneError as exc:
                self._raise_if_job_lost(job_id, exc, api="_voice")
                guard.note_failure(exc)
                time.sleep(poll_interval)
                continue
            guard.note_success()
            status = job.get("status", "")
            if status in ("completed", "failed", "cancelled"):
                return job
            # A restart-recovered job can land as cancelled while we poll;
            # the next iteration returns it (fail-visible, never zombie-poll).
            if is_canceled is not None and is_canceled():
                logger.info("wait_for_voice_job %s interrupted by cancel", job_id)
                raise MLXFineTuneError(f"voice job {job_id} cancelled by user")
            time.sleep(poll_interval)
        raise MLXFineTuneError(f"voice job {job_id} timed out after {timeout}s")

    # ------------------------------------------------------------------
    # Adapter management
    # ------------------------------------------------------------------

    def merge_adapter(
        self,
        model: str,
        adapter_path: str,
        output_path: str = "",
        dequantize: bool = False,
        upload_repo: str = "",
        merge_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Merge a trained LoRA/DoRA adapter into the base model via fusion-mlx.

        POST /v1/merge-adapter (convert router, admin-gated). fusion-mlx
        loads base+adapter, fuses LoRA/DoRA layers, optionally dequantizes,
        and writes SafeTensors to output_path. Returns {status, model,
        output_path}. This is a synchronous call (blocks until merge done).
        """
        # Catalog ids are dash-form (mlx-community--Qwen3-0.6B-4bit) but the
        # merge endpoint's base model must be the slash repo id — hf rejects
        # "--" in repo_id (#100).
        if "--" in model:
            model = model.replace("--", "/")
            logger.info("merge_adapter: normalized catalog id to %s", model)
        timeout = merge_timeout
        if timeout is None:
            raw = os.environ.get("FUSION_TRAINER_MERGE_TIMEOUT", "").strip()
            try:
                timeout = float(raw) if raw else MERGE_CALL_TIMEOUT
            except ValueError:
                logger.warning(
                    "FUSION_TRAINER_MERGE_TIMEOUT %r not a number — using default %ss",
                    raw,
                    MERGE_CALL_TIMEOUT,
                )
                timeout = MERGE_CALL_TIMEOUT
        if not timeout or timeout <= 0:
            timeout = None
        body: dict[str, Any] = {
            "model": model,
            "adapter_path": adapter_path,
            "dequantize": dequantize,
        }
        if output_path:
            body["output_path"] = output_path
        if upload_repo:
            body["upload_repo"] = upload_repo
        logger.info(
            "merge_adapter: model=%s adapter=%s -> %s (dequantize=%s, timeout=%ss)",
            model,
            adapter_path,
            output_path or "(auto)",
            dequantize,
            timeout if timeout else "client-default",
        )
        result = self._request(
            "POST",
            f"{self._base}{MERGE_ADAPTER_PATH}",
            json_body=body,
            max_retries=1,
            timeout=timeout,
        )
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("merge_adapter returned non-dict")

    def list_adapters(self, model_id: str = "") -> list[dict[str, Any]]:
        # A8 note: a read/list probe for GUI refresh + publish precheck — fail
        # fast (one attempt) so a down fusion-mlx doesn't hang a refresh for
        # ~45s of retried backoffs. Training polls keep the retry budget.
        params = {"model_id": model_id} if model_id else None
        result = self._request(
            "GET", f"{self._base}{ADAPTERS_PATH}", params=params, max_retries=1
        )
        if isinstance(result, list):
            return result
        raise MLXFineTuneError("list_adapters returned non-list")

    def serve_adapter(self, model_id: str, adapter_name: str) -> dict[str, Any]:
        result = self._request(
            "POST",
            f"{self._base}{ADAPTERS_PATH}/{model_id}/{adapter_name}/serve",
        )
        if isinstance(result, dict):
            return result
        raise MLXFineTuneError("serve_adapter returned non-dict")

    # ------------------------------------------------------------------
    # Dataset staging
    # ------------------------------------------------------------------

    @staticmethod
    def stage_dataset(
        samples: list[dict[str, Any]],
        dest_dir: str | Path,
        filename: str = "train.jsonl",
    ) -> str:
        """Write samples to a jsonl file fusion-mlx can consume.

        mlx_lm.tuner accepts {"text": "..."} or {"messages": [...]}.
        Fusion-Trainer's DatasetLoader yields {"input","output"} dicts;
        we convert to chat messages so the tokenizer's chat template
        applies correctly and mask_prompt can work.
        """
        dest = Path(dest_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        out_path = dest / filename
        with open(out_path, "w") as f:
            for item in samples:
                if "messages" in item or "text" in item:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                else:
                    inp = item.get("input", "")
                    outp = item.get("output", "")
                    messages = []
                    # #69: Alpaca system field → first chat message so the
                    # chat template renders it during training (matches the
                    # serving shape, which always has a system role).
                    system_text = str(item.get("system", "") or "")
                    if system_text:
                        messages.append({"role": "system", "content": system_text})
                    messages.extend(
                        [
                            {"role": "user", "content": str(inp)},
                            {"role": "assistant", "content": str(outp)},
                        ]
                    )
                    f.write(
                        json.dumps({"messages": messages}, ensure_ascii=False) + "\n"
                    )
        logger.info("Staged %d samples to %s", len(samples), out_path)
        # Return the DIRECTORY, not the file: mlx_lm.tuner.load_local_dataset
        # treats data_path as a dir and looks for {train,valid,test}.jsonl in it.
        return str(dest)
