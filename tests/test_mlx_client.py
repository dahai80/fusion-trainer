"""Unit tests for MLXFineTuneClient header/port wiring.

Covers the two blocking bugs for real training:
  - admin route header X-Fusion-Route: admin (fusion-mlx requires it)
  - default port 11434 (fusion-mlx direct; R16 — gateway 11432 does not
    proxy /admin/api/fine-tune/*). Overridable via FUSION_MLX_PORT.
"""

from __future__ import annotations

import hashlib

import httpx
import pytest

from fusion_trainer.config import _default_mlx_port
from fusion_trainer.mlx_client import (
    MERGE_CALL_TIMEOUT,
    MLXFineTuneClient,
    MLXFineTuneError,
)


class TestDefaultPort:
    def test_default_port_is_direct(self, monkeypatch):
        monkeypatch.delenv("FUSION_MLX_PORT", raising=False)
        assert _default_mlx_port() == 11434

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_PORT", "12000")
        assert _default_mlx_port() == 12000


def test_loaded_model_verification_uses_residency_not_registration(monkeypatch):
    client = MLXFineTuneClient(port=11434)
    seen = []
    monkeypatch.setattr(
        client,
        "_request",
        lambda method, url, max_retries: seen.append((method, url))
        or {"loaded_models": ["mlx-community--Qwen3.5-0.8B-MLX-8bit"]},
    )
    assert client.verify_model_loaded("mlx-community/Qwen3.5-0.8B-MLX-8bit")
    assert seen == [("GET", "http://localhost:11434/props")]
    try:
        client.verify_model_loaded("mlx-community/Qwen3.5-9B-4bit")
    except RuntimeError as exc:
        assert "not loaded" in str(exc)
    else:
        raise AssertionError("registered-only model must be rejected")


class TestAdminRouteHeader:
    def test_route_header_always_present(self):
        client = MLXFineTuneClient(port=11434)
        assert client._headers.get("X-Fusion-Route") == "admin"

    def test_route_header_with_token(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_ADMIN_TOKEN", "secret-token")
        client = MLXFineTuneClient(port=11434)
        assert client._headers.get("X-Fusion-Route") == "admin"
        assert client._headers.get("Authorization") == "Bearer secret-token"

    def test_no_auth_header_without_token(self, monkeypatch, tmp_path):
        # #80: resolve_api_key falls back to ~/.fusion-mlx/settings.json —
        # point HOME at an empty tmp dir and clear the fusion_core settings
        # cache so the test is hermetic on machines that DO have the file.
        import fusion_core.config as fc_config

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("FUSION_MLX_ADMIN_TOKEN", raising=False)
        fc_config._SETTINGS_CACHE.clear()
        client = MLXFineTuneClient(port=11434)
        assert client._headers.get("X-Fusion-Route") == "admin"
        assert "Authorization" not in client._headers
        fc_config._SETTINGS_CACHE.clear()

    def test_settings_json_fallback_auth(self, monkeypatch, tmp_path):
        # #80: no env token, but ~/.fusion-mlx/settings.json carries
        # auth.api_key — resolve_api_key picks it up as the Bearer token.
        import fusion_core.config as fc_config

        settings_dir = tmp_path / ".fusion-mlx"
        settings_dir.mkdir()
        (settings_dir / "settings.json").write_text(
            '{"auth": {"api_key": "settings-json-token"}}'
        )
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("FUSION_MLX_ADMIN_TOKEN", raising=False)
        fc_config._SETTINGS_CACHE.clear()
        try:
            client = MLXFineTuneClient(port=11434)
            assert client._headers.get("Authorization") == "Bearer settings-json-token"
        finally:
            fc_config._SETTINGS_CACHE.clear()

    def test_explicit_token_overrides_env(self, monkeypatch):
        monkeypatch.setenv("FUSION_MLX_ADMIN_TOKEN", "env-token")
        client = MLXFineTuneClient(port=11434, admin_token="explicit-token")
        assert client._headers.get("Authorization") == "Bearer explicit-token"


class TestFusionSourceHeader:
    # Bridge/model-manager hosts must declare X-Fusion-Source: model-hub —
    # merge/serve model-management endpoints are gated on it
    # (fusion-mlx auth.py:531). #100: the declaration is sent by default
    # (env FUSION_MLX_SOURCE overrides; explicit arg wins) — a merge
    # through the gateway 403s without it.
    def test_source_header_when_set(self):
        client = MLXFineTuneClient(port=11434, source="model-hub")
        assert client._headers.get("X-Fusion-Source") == "model-hub"

    def test_model_hub_by_default(self):
        client = MLXFineTuneClient(port=11434)
        assert client._headers.get("X-Fusion-Source") == "model-hub"


class TestBaseURL:
    def test_base_url_includes_port(self):
        client = MLXFineTuneClient(port=11434)
        assert client._base == "http://localhost:11434"


class TestScoreReward:
    # fusion-mlx #431: score_reward POST /admin/api/fine-tune/reward/score
    def test_score_reward_happy_path(self, monkeypatch):
        captured = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {
                    "rewards": [6.7, -7.2],
                    "model_id": "qwen-0.6b",
                    "adapter_name": "rm-adapter",
                }

            @property
            def text(self):
                return ""

        # A8: all egress now goes through the pooled self._http.request, so
        # mock that instead of the module-level httpx.post.
        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                captured["url"] = url
                captured["json"] = json
                return _Resp()

            def close(self):
                pass

        client = MLXFineTuneClient(port=11434, admin_token="tok")
        client._http = _FakeHttp()
        result = client.score_reward(
            model_id="qwen-0.6b",
            adapter_name="rm-adapter",
            prompt="hello",
            completions=["a", "b"],
        )
        assert result["rewards"] == [6.7, -7.2]
        assert captured["url"].endswith("/admin/api/fine-tune/reward/score")
        assert captured["json"]["model_id"] == "qwen-0.6b"
        assert captured["json"]["adapter_name"] == "rm-adapter"
        assert captured["json"]["prompt"] == "hello"
        assert captured["json"]["completions"] == ["a", "b"]
        assert client._headers["Authorization"] == "Bearer tok"

    def test_score_reward_raises_on_error(self, monkeypatch):
        class _Resp:
            status_code = 404
            text = "adapter not found"

            def json(self):
                return {}

        from fusion_trainer.mlx_client import MLXFineTuneError

        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/props"):
                    return _PropsResp()
                return _Resp()

            def close(self):
                pass

        client = MLXFineTuneClient(port=11434)
        client._http = _FakeHttp()
        import pytest

        with pytest.raises(MLXFineTuneError, match="404"):
            client.score_reward("m", "a", "p", ["c"])


def test_job_event_cursor_synthesizes_from_progress():
    # fusion-mlx to_dict carries no events array — cursor falls back to the
    # `progress` snapshot and emits one train_loss event per advanced step.
    from fusion_trainer.mlx_client import _JobEventCursor

    c = _JobEventCursor()
    assert c.collect({"status": "running", "progress": {"step": 0}}) == []
    ev1 = c.collect(
        {
            "status": "running",
            "progress": {"step": 1, "train_loss": 1.5, "val_loss": 1.2},
        }
    )
    assert len(ev1) == 1 and ev1[0]["type"] == "train_loss" and ev1[0]["step"] == 1
    # same step again: no duplicate
    assert (
        c.collect({"status": "running", "progress": {"step": 1, "train_loss": 1.5}})
        == []
    )
    ev2 = c.collect({"status": "running", "progress": {"step": 2, "train_loss": 1.1}})
    assert ev2[0]["step"] == 2


def test_job_event_cursor_prefers_events_array():
    from fusion_trainer.mlx_client import _JobEventCursor

    c = _JobEventCursor()
    job = {
        "events": [{"type": "train_loss", "step": 1}, {"type": "val_loss", "step": 1}]
    }
    assert len(c.collect(job)) == 2
    assert c.collect(job) == []


def test_client_default_fusion_source_header(monkeypatch):
    # #100: model-management endpoints are gated on X-Fusion-Source; the
    # client declares model-hub by default, FUSION_MLX_SOURCE overrides,
    # an explicit constructor arg wins over both.
    monkeypatch.delenv("FUSION_MLX_SOURCE", raising=False)
    assert MLXFineTuneClient(port=11434)._headers["X-Fusion-Source"] == "model-hub"
    monkeypatch.setenv("FUSION_MLX_SOURCE", "trainer-console")
    assert (
        MLXFineTuneClient(port=11434)._headers["X-Fusion-Source"] == "trainer-console"
    )
    assert (
        MLXFineTuneClient(port=11434, source="explicit")._headers["X-Fusion-Source"]
        == "explicit"
    )


def test_merge_adapter_normalizes_catalog_id():
    # #100: merge-adapter base model must be the slash repo id; the dash
    # catalog form is rejected by hf ("Cannot have -- in repo_id").
    client = MLXFineTuneClient(port=11434)
    captured = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

        text = "{}"

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            captured["body"] = json
            captured["timeout"] = timeout
            return _FakeResp()

    client._http = _FakeHttp()
    client.merge_adapter("mlx-community--Qwen3-0.6B-4bit", "/tmp/adapter")
    assert captured["body"]["model"] == "mlx-community/Qwen3-0.6B-4bit"
    # #104: synchronous merge must not ride the 30s client default
    assert captured["timeout"] == MERGE_CALL_TIMEOUT
    client.merge_adapter("sft_1795605347026_00eee724-20261125-191812", "/tmp/a")
    assert captured["body"]["model"] == "sft_1795605347026_00eee724-20261125-191812"


def test_merge_adapter_timeout_env_and_explicit(monkeypatch):
    client = MLXFineTuneClient(port=11434)
    captured = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

        text = "{}"

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            captured["timeout"] = timeout
            return _FakeResp()

    client._http = _FakeHttp()
    monkeypatch.setenv("FUSION_TRAINER_MERGE_TIMEOUT", "60")
    client.merge_adapter("m", "/tmp/a")
    assert captured["timeout"] == 60.0
    monkeypatch.setenv("FUSION_TRAINER_MERGE_TIMEOUT", "not-a-number")
    client.merge_adapter("m", "/tmp/a")
    assert captured["timeout"] == MERGE_CALL_TIMEOUT
    monkeypatch.setenv("FUSION_TRAINER_MERGE_TIMEOUT", "0")
    client.merge_adapter("m", "/tmp/a")
    # falls back to the client default (httpx USE_CLIENT_DEFAULT sentinel)
    assert captured["timeout"] == httpx.USE_CLIENT_DEFAULT
    client.merge_adapter("m", "/tmp/a", merge_timeout=99)
    assert captured["timeout"] == 99  # explicit arg beats env


def test_chat_completions_forwards_timeout():
    # #104 follow-up: _chat_completions_raw accepted `timeout` but never
    # forwarded it — the 30s pooled default silently won and the post-merge
    # validation probe timed out against a cold-loading model.
    client = MLXFineTuneClient(port=11434)
    captured = {}

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "pong"}}], "usage": {}}

        text = "{}"

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            captured["timeout"] = timeout
            return _FakeResp()

    client._http = _FakeHttp()
    completions = client.chat_completions(model_id="m", messages=[], timeout=99)
    assert completions == ["pong"]
    assert captured["timeout"] == 99


def test_chat_completions_forwards_adapter_path(tmp_path):
    client = MLXFineTuneClient(port=11434)
    captured = {}
    adapter_dir = tmp_path / "adapter-dir"
    adapter_dir.mkdir()
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights")

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "pong"}}], "usage": {}}

        text = "{}"

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            captured["json"] = json
            return _FakeResp()

    client._http = _FakeHttp()
    assert client.chat_completions("m", [], adapter_path=str(adapter_dir)) == ["pong"]
    assert captured["json"]["adapters"] == str(adapter_dir)
    assert captured["json"]["execution_identity"] == {
        "expected_adapter_sha256": hashlib.sha256(b"weights").hexdigest()
    }

    captured.clear()
    assert client.chat_completions("m", [], adapter_path="") == ["pong"]
    assert "adapters" not in captured["json"]

    captured.clear()
    assert client.chat_completions("m", []) == ["pong"]
    assert "adapters" not in captured["json"]


def test_chat_completions_with_usage_forwards_adapter_path(tmp_path):
    client = MLXFineTuneClient(port=11434)
    captured = {}
    adapter_dir = tmp_path / "adapter-dir"
    adapter_dir.mkdir()
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights")

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "choices": [{"message": {"content": "pong"}}],
                "usage": {"completion_tokens": 3},
            }

        text = "{}"

    class _FakeHttp:
        def request(self, method, url, json=None, params=None, timeout=None):
            captured["json"] = json
            return _FakeResp()

    client._http = _FakeHttp()
    completions, usage = client.chat_completions_with_usage(
        "m", [], adapter_path=str(adapter_dir)
    )
    assert completions == ["pong"]
    assert usage == {"completion_tokens": 3}
    assert captured["json"]["adapters"] == str(adapter_dir)
    assert captured["json"]["execution_identity"] == {
        "expected_adapter_sha256": hashlib.sha256(b"weights").hexdigest()
    }


class TestVerifyAdapterExecutionIdentity:
    def _client(self, monkeypatch, tmp_path):
        import fusion_core.config as fc_config

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("FUSION_MLX_ADMIN_TOKEN", raising=False)
        fc_config._SETTINGS_CACHE.clear()
        client = MLXFineTuneClient(port=11434)
        fc_config._SETTINGS_CACHE.clear()
        return client

    def test_verified_load_posts_expected_digest_and_reports_verified(
        self, monkeypatch, tmp_path
    ):
        client = self._client(monkeypatch, tmp_path)
        seen = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {
                    "status": "loaded",
                    "execution_identity": {
                        "model_id": "base",
                        "adapter_path": "/tmp/adapter-dir",
                        "adapter_sha256": "a" * 64,
                    },
                }

        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/props"):
                    return _PropsResp()
                seen["method"] = method
                seen["url"] = url
                seen["body"] = json
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client.verify_model_loaded("base")
        result = client.verify_adapter_execution_identity("/tmp/adapter-dir", "a" * 64)
        assert seen["method"] == "POST"
        assert seen["url"].endswith("/admin/api/adapters/load")
        assert seen["body"]["base_model_id"] == "base"
        assert seen["body"]["adapter_path"] == "/tmp/adapter-dir"
        assert seen["body"]["expected_adapter_sha256"] == "a" * 64
        assert result["verified"] is True
        assert result["adapter_weight_sha256"] == "a" * 64
        assert result["adapter_path"] == "/tmp/adapter-dir"

    def test_digest_mismatch_from_server_fails_closed(self, monkeypatch, tmp_path):
        client = self._client(monkeypatch, tmp_path)

        class _Resp:
            status_code = 409
            text = '{"detail":"adapter_sha256 mismatch"}'

        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/props"):
                    return _PropsResp()
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client.verify_model_loaded("base")
        with pytest.raises(MLXFineTuneError) as exc:
            client.verify_adapter_execution_identity("/tmp/adapter-dir", "b" * 64)
        assert exc.value.status_code == 409

    def test_missing_endpoint_fails_closed(self, monkeypatch, tmp_path):
        client = self._client(monkeypatch, tmp_path)

        class _Resp:
            status_code = 404
            text = "not found"

        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/props"):
                    return _PropsResp()
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client.verify_model_loaded("base")
        with pytest.raises(MLXFineTuneError):
            client.verify_adapter_execution_identity("/tmp/adapter-dir", "b" * 64)

    def test_no_base_model_known_fails_closed(self, monkeypatch, tmp_path):
        client = self._client(monkeypatch, tmp_path)
        with pytest.raises(MLXFineTuneError):
            client.verify_adapter_execution_identity("/tmp/adapter-dir", "b" * 64)

    def test_returned_identity_digest_mismatch_fails_closed(
        self, monkeypatch, tmp_path
    ):
        client = self._client(monkeypatch, tmp_path)

        class _Resp:
            status_code = 200

            def json(self):
                return {
                    "status": "loaded",
                    "execution_identity": {
                        "model_id": "base",
                        "adapter_path": "/tmp/adapter-dir",
                        "adapter_sha256": "c" * 64,
                    },
                }

        class _PropsResp:
            status_code = 200

            def json(self):
                return {"loaded_models": ["base"]}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/props"):
                    return _PropsResp()
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client.verify_model_loaded("base")
        with pytest.raises(MLXFineTuneError):
            client.verify_adapter_execution_identity("/tmp/adapter-dir", "b" * 64)


class TestAdapterChatIdentityPin:
    def _client(self, monkeypatch, tmp_path):
        import fusion_core.config as fc_config

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("FUSION_MLX_ADMIN_TOKEN", raising=False)
        fc_config._SETTINGS_CACHE.clear()
        client = MLXFineTuneClient(port=11434)
        fc_config._SETTINGS_CACHE.clear()
        return client

    def test_adapter_chat_carries_expected_digest_pin(self, monkeypatch, tmp_path):
        client = self._client(monkeypatch, tmp_path)
        adapter_dir = tmp_path / "adapter-dir"
        adapter_dir.mkdir()
        (adapter_dir / "adapters.safetensors").write_bytes(b"weights")
        digest = hashlib.sha256(b"weights").hexdigest()
        seen = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {"choices": [], "usage": {}}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/v1/chat/completions"):
                    seen["body"] = json
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client._chat_completions_raw(
            "base", [{"role": "user", "content": "hi"}], adapter_path=str(adapter_dir)
        )
        assert seen["body"]["adapters"] == str(adapter_dir)
        assert seen["body"]["execution_identity"] == {"expected_adapter_sha256": digest}

    def test_base_only_chat_carries_no_pin(self, monkeypatch, tmp_path):
        client = self._client(monkeypatch, tmp_path)
        seen = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {"choices": [], "usage": {}}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                if url.endswith("/v1/chat/completions"):
                    seen["body"] = json
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        client._chat_completions_raw("base", [{"role": "user", "content": "hi"}])
        assert "execution_identity" not in seen["body"]

    def test_adapter_chat_with_missing_weights_fails_closed(
        self, monkeypatch, tmp_path
    ):
        client = self._client(monkeypatch, tmp_path)
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        class _Resp:
            status_code = 200

            def json(self):
                return {"choices": [], "usage": {}}

        class _FakeHttp:
            def request(self, method, url, json=None, params=None, timeout=None):
                return _Resp()

            def close(self):
                pass

        client._http = _FakeHttp()
        with pytest.raises(MLXFineTuneError):
            client._chat_completions_raw(
                "base",
                [{"role": "user", "content": "hi"}],
                adapter_path=str(empty_dir),
            )
