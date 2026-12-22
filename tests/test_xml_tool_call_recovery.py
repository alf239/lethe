"""Tests for recovering XML tool calls emitted as plain-text content."""

import json

import pytest

from lethe.memory.llm import AsyncLLMClient, LLMConfig
from lethe.utils import extract_xml_tool_calls, strip_model_tags

LEAKED_CALL = (
    "<tool_call>\n"
    "<function=bash>\n"
    "<parameter=command>\n"
    "echo hi\n"
    "</parameter>\n"
    "<parameter=description>\n"
    "Say hi\n"
    "</parameter>\n"
    "<parameter=timeout>\n"
    "30\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def test_extract_qwen_xml_tool_call_from_content():
    content = strip_model_tags(LEAKED_CALL)
    remaining, calls = extract_xml_tool_calls(content)

    assert remaining == ""
    assert len(calls) == 1
    call = calls[0]
    assert call["type"] == "function"
    assert call["id"].startswith("call_xml_")
    assert call["function"]["name"] == "bash"
    args = json.loads(call["function"]["arguments"])
    assert args == {
        "command": "echo hi",
        "description": "Say hi",
        "timeout": "30",
    }


def test_extract_preserves_surrounding_text_and_multiple_calls():
    content = (
        "I'll inspect both files.\n"
        + LEAKED_CALL
        + "\nAnd this one too.\n"
        + "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=command>\nls\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "Done checking."
    )
    remaining, calls = extract_xml_tool_calls(content)

    assert len(calls) == 2
    assert [c["function"]["name"] for c in calls] == ["bash", "bash"]
    assert remaining == "I'll inspect both files.\n\nAnd this one too.\n\nDone checking."


def test_extract_json_in_xml_tool_call():
    content = (
        '<tool_call>{"name": "bash", "arguments": {"command": "pwd"}}</tool_call>'
    )
    remaining, calls = extract_xml_tool_calls(content)

    assert remaining == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "bash"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "pwd"}


def test_extract_leaves_malformed_or_plain_content_untouched():
    for content in (
        "<tool_call>\nnot a call\n</tool_call>",
        "<tool_call>\n<function=bash>unclosed",
        "Just a normal answer mentioning <tool_call> in prose.",
    ):
        remaining, calls = extract_xml_tool_calls(content)
        assert calls == []
        assert remaining == content


def test_recover_coerces_arguments_to_schema_types(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig(provider="openrouter", model="openrouter/local/test", api_base="http://127.0.0.1:8000/v1")
    client = AsyncLLMClient(config=config, system_prompt="test")

    def bash(command: str, timeout: int = 120, run_in_background: bool = False):
        """Run a command."""

    client.add_tool(
        bash,
        {
            "name": "bash",
            "description": "Run a command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "run_in_background": {"type": "boolean"},
                },
                "required": ["command"],
            },
        },
    )

    content = (
        "<tool_call>\n<function=bash>\n"
        "<parameter=command>\n42\n</parameter>\n"
        "<parameter=timeout>\n30\n</parameter>\n"
        "<parameter=run_in_background>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    remaining, calls = client._recover_xml_tool_calls(content)
    args = json.loads(calls[0]["function"]["arguments"])
    assert remaining == ""
    assert args == {"command": "42", "timeout": 30, "run_in_background": True}


def test_load_messages_sanitizes_leaked_xml_from_history(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig(provider="openrouter", model="openrouter/local/test")
    client = AsyncLLMClient(config=config, system_prompt="test")

    client.load_messages([
        {"role": "user", "content": "run echo hi", "metadata": {}},
        {"role": "assistant", "content": LEAKED_CALL, "metadata": {}},
        {"role": "user", "content": "try again", "metadata": {}},
        {"role": "assistant", "content": "Sure." + LEAKED_CALL, "metadata": {}},
        {"role": "assistant", "content": "Here is the answer.", "metadata": {}},
    ])

    loaded = [(m.role, m.content) for m in client.context.messages]
    assert loaded == [
        ("user", "run echo hi"),
        ("user", "try again"),
        ("assistant", "Sure."),
        ("assistant", "Here is the answer."),
    ]


@pytest.mark.asyncio
async def test_chat_executes_tool_call_leaked_as_xml(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig(provider="openrouter", model="openrouter/local/test")
    client = AsyncLLMClient(config=config, system_prompt="test")

    executed = []

    def bash(command: str, description: str = "", timeout: int = 120):
        """Run a command."""
        executed.append((command, timeout))
        return "hi there"

    client.add_tool(bash)

    responses = [
        {"choices": [{"message": {"content": LEAKED_CALL, "tool_calls": None}}]},
        {"choices": [{"message": {"content": "It printed: hi there"}}]},
    ]
    calls = []

    async def fake_call_api():
        calls.append(1)
        return responses.pop(0)

    client._call_api = fake_call_api

    result = await client.chat("Run echo hi")

    assert result == "It printed: hi there"
    assert executed == [("echo hi", 30)]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_final_call_forbids_tools_without_removing_them_from_prompt(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig(provider="openrouter", model="openrouter/local/test")
    client = AsyncLLMClient(config=config, system_prompt="test")

    def bash(command: str):
        """Run a command."""
        return "ok"

    client.add_tool(bash)
    captured = {}

    async def fake_call_with_retry(kwargs, log_type, max_retries=5):
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "Final answer."}}]}

    client._call_with_retry = fake_call_with_retry
    result = await client._call_api_no_tools()
    assert result["choices"][0]["message"]["content"] == "Final answer."
    assert captured["tool_choice"] == "none"
    assert [t["function"]["name"] for t in captured["tools"]] == ["bash"]


@pytest.mark.asyncio
async def test_final_response_never_returns_raw_xml_tool_call(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config = LLMConfig(provider="openrouter", model="openrouter/local/test")
    client = AsyncLLMClient(config=config, system_prompt="test")

    def noop():
        """Do nothing."""
        return "ok"

    client.add_tool(noop)

    async def fake_call_api():
        return {
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {"name": "noop", "arguments": "{}"},
                    }],
                }
            }]
        }

    async def fake_call_api_no_tools():
        return {"choices": [{"message": {"content": LEAKED_CALL}}]}

    client._call_api = fake_call_api
    client._call_api_no_tools = fake_call_api_no_tools

    result = await client.chat("Do the task", max_tool_iterations=10)
    assert "<tool_call>" not in result
    assert result == "Task processing limit reached. The work done so far has been saved."
