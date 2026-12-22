"""Tests for first-class local provider, api_base propagation, and macOS Brainstem fixes."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lethe.actor import ActorConfig, ActorRegistry
from lethe.actor.brainstem import Brainstem
from lethe.memory.llm import AsyncLLMClient, LLMConfig, Message


def test_local_provider_config_and_kwargs(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    cfg = LLMConfig(
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
    )
    assert cfg.provider == "local"
    assert cfg.model == "openai/local/Qwen4-35B-A3B-Uncensored"
    assert cfg.model_aux == "openai/local/Qwen4-35B-A3B-Uncensored"
    assert cfg.api_base == "http://127.0.0.1:8000/v1"


def test_local_provider_requires_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    with pytest.raises(ValueError, match="LLM_MODEL must be set"):
        LLMConfig(api_base="http://127.0.0.1:8000/v1")


@pytest.mark.asyncio
async def test_local_provider_api_kwargs_include_base_and_key(monkeypatch):
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = LLMConfig(
        provider="local",
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
    )
    client = AsyncLLMClient(config=cfg, system_prompt="sys")
    kwargs = await client._get_api_kwargs()
    assert kwargs["model"] == "openai/local/Qwen4-35B-A3B-Uncensored"
    assert kwargs["api_base"] == "http://127.0.0.1:8000/v1"
    assert kwargs["api_key"] == "local"


def test_summarize_messages_sync_forwards_api_base(monkeypatch):
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = LLMConfig(
        provider="local",
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
    )
    client = AsyncLLMClient(config=cfg, system_prompt="sys")

    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        resp = MagicMock()
        resp.choices = [MagicMock(message=MagicMock(content="concise summary"))]
        return resp

    with patch("lethe.memory.llm.completion", side_effect=fake_completion):
        summary = client._summarize_messages_sync([Message(role="user", content="hello")], "")

    assert summary == "concise summary"
    assert captured["api_base"] == "http://127.0.0.1:8000/v1"
    assert captured["api_key"] == "local"
    assert captured["model"] == "openai/local/Qwen4-35B-A3B-Uncensored"


@pytest.mark.asyncio
async def test_heartbeat_forwards_api_base(monkeypatch):
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = LLMConfig(
        provider="local",
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
    )
    client = AsyncLLMClient(config=cfg, system_prompt="sys")

    captured = {}

    async def fake_call_with_retry(kwargs, log_type, max_retries=5):
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    client._call_with_retry = fake_call_with_retry
    result = await client.heartbeat("ping")

    assert result == "ok"
    assert captured["api_base"] == "http://127.0.0.1:8000/v1"
    assert captured["api_key"] == "local"


def test_brainstem_macos_rss_and_local_auth_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

    class DummySettings:
        workspace_dir = tmp_path
        memory_dir = tmp_path
        lethe_config_dir = tmp_path
        db_path = tmp_path / "lethe.db"
        llm_api_base = "http://127.0.0.1:8000/v1"

    registry = ActorRegistry()
    cortex = registry.spawn(ActorConfig(name="cortex", group="main", goals="serve"), is_principal=True)
    stem = Brainstem(registry=registry, settings=DummySettings(), cortex_id=cortex.id, install_dir=str(tmp_path))

    # Simulate macOS reporting 256 MB in bytes (256 * 1024 * 1024)
    fake_rusage = MagicMock(ru_maxrss=256 * 1024 * 1024)
    with patch.object(sys, "platform", "darwin"), patch("resource.getrusage", return_value=fake_rusage):
        snap = stem._collect_resource_snapshot()

    assert snap["process_rss_mb"] == 256
    assert snap["auth_mode"] == "local"


@pytest.mark.asyncio
async def test_reasoning_effort_applied_per_role_with_allowed_openai_params(monkeypatch):
    monkeypatch.delenv("LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg = LLMConfig(
        provider="local",
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
        reasoning_effort="high",
        reasoning_effort_aux="low",
    )
    client = AsyncLLMClient(config=cfg, system_prompt="sys")

    main_kwargs = await client._get_api_kwargs(use_aux=False)
    assert main_kwargs["reasoning_effort"] == "high"
    assert "reasoning_effort" in main_kwargs["allowed_openai_params"]

    aux_kwargs = await client._get_api_kwargs(use_aux=True)
    assert aux_kwargs["reasoning_effort"] == "low"
    assert "reasoning_effort" in aux_kwargs["allowed_openai_params"]


def test_active_turn_tool_results_preserved_for_kv_cache_while_older_turns_skimmed():
    cfg = LLMConfig(
        provider="local",
        model="local/Qwen4-35B-A3B-Uncensored",
        api_base="http://127.0.0.1:8000/v1",
    )
    client = AsyncLLMClient(config=cfg, system_prompt="sys")
    long_out = "\n".join(f"line {i}" for i in range(20))

    # Earlier turn with a tool call
    client.context.add_message(Message(role="user", content="turn 1"))
    client.context.add_message(Message(
        role="assistant",
        content="",
        tool_calls=[{"id": "call-old", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
    ))
    client.context.add_message(Message(role="tool", content=long_out, tool_call_id="call-old", name="bash"))
    client.context.add_message(Message(role="assistant", content="done 1"))

    # Active turn with TWO sequential tool calls
    client.context.add_message(Message(role="user", content="turn 2"))
    client.context.add_message(Message(
        role="assistant",
        content="",
        tool_calls=[{"id": "call-cur-1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
    ))
    client.context.add_message(Message(role="tool", content=long_out, tool_call_id="call-cur-1", name="bash"))
    client.context.add_message(Message(
        role="assistant",
        content="",
        tool_calls=[{"id": "call-cur-2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
    ))
    client.context.add_message(Message(role="tool", content=long_out, tool_call_id="call-cur-2", name="bash"))

    built = client.context.build_messages()
    tool_msgs = {m["tool_call_id"]: m["content"] for m in built if m["role"] == "tool"}

    # Earlier turn's tool output is skimmed
    assert "more lines skipped" in tool_msgs["call-old"]
    # Both tool outputs in the active turn remain intact (append-only prefix)
    assert tool_msgs["call-cur-1"] == long_out
    assert tool_msgs["call-cur-2"] == long_out

