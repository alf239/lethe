"""Text processing utilities."""

import json
import re
import uuid


def strip_model_tags(content: str) -> str:
    """Strip reasoning and wrapper tags from model output.
    
    Removes:
    - <think>...</think> blocks (Kimi reasoning)
    - <thinking>...</thinking> blocks (Claude extended thinking)
    - <result>...</result> wrapper (keeps inner content)
    - <|tool_calls_section_begin|> and similar (Kimi tool markers)
    
    Args:
        content: Raw model output
        
    Returns:
        Cleaned content with tags stripped
    """
    if not content:
        return content
    
    # Strip thinking blocks entirely
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
    content = re.sub(r'<thinking>.*?</thinking>', '', content, flags=re.DOTALL)
    
    # Strip result wrapper but keep inner content
    content = re.sub(r'<result>\s*', '', content)
    content = re.sub(r'\s*</result>', '', content)
    
    # Strip Kimi tool call markers (these should be in tool_calls field, not content)
    content = re.sub(r'<\|tool_calls_section_begin\|>.*', '', content, flags=re.DOTALL)
    content = re.sub(r'<\|tool_call_begin\|>.*', '', content, flags=re.DOTALL)
    
    return content.strip()


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_QWEN_FUNCTION_RE = re.compile(r"<function=([^<>\s]+)>", re.DOTALL)
_QWEN_PARAMETER_RE = re.compile(
    r"<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL
)


def _parse_xml_tool_call(body: str):
    """Parse one <tool_call> body into (name, arguments dict), or None.

    Supports Qwen's XML layout:
        <function=NAME>
        <parameter=KEY>
        VALUE
        </parameter>
        </function>
    and the JSON-in-XML layout some Qwen templates use:
        {"name": "NAME", "arguments": {...}}
    """
    function = _QWEN_FUNCTION_RE.search(body)
    if function:
        name = function.group(1).strip()
        rest = body[function.end():]
        rest = re.sub(r"\s*</function>\s*\Z", "", rest, flags=re.DOTALL)
        arguments = {}
        for match in _QWEN_PARAMETER_RE.finditer(rest):
            key = match.group(1).strip()
            value = match.group(2)
            # Qwen's XML puts the value on its own lines between the tags;
            # drop the single layout newline on each side, keep the value.
            if value.startswith("\n"):
                value = value[1:]
            if value.endswith("\n"):
                value = value[:-1]
            arguments[key] = value
        if name:
            return name, arguments
        return None

    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return None
    if isinstance(obj, dict):
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = fn.get("name")
        raw_arguments = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(raw_arguments, str):
            try:
                raw_arguments = json.loads(raw_arguments)
            except (ValueError, TypeError):
                raw_arguments = {}
        if isinstance(name, str) and name.strip() and isinstance(raw_arguments, dict):
            return name.strip(), raw_arguments
    return None


def extract_xml_tool_calls(content: str):
    """Recover tool calls that a model emitted as plain text.

    Qwen models sometimes write their native XML tool-call format into the
    assistant message content instead of the API's structured tool_calls
    field (e.g. when a server has no tool policy to parse it, or when the
    model imitates earlier leaked calls). Such content must never be sent to
    the user as an answer.

    Args:
        content: Assistant message content.

    Returns:
        (remaining_content, tool_calls) where tool_calls are OpenAI-style
        dicts ready for the normal tool execution loop. Blocks that could
        not be parsed are left untouched in remaining_content.
    """
    if not content or "<tool_call>" not in content:
        return content, []

    matches = list(_TOOL_CALL_BLOCK_RE.finditer(content))
    if not matches:
        return content, []

    tool_calls = []
    pieces = []
    position = 0
    for match in matches:
        parsed = _parse_xml_tool_call(match.group(1))
        if parsed is None:
            continue
        pieces.append(content[position:match.start()])
        position = match.end()
        name, arguments = parsed
        tool_calls.append({
            "id": f"call_xml_{uuid.uuid4().hex[:16]}_{len(tool_calls)}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })

    if not tool_calls:
        return content, []

    pieces.append(content[position:])
    cleaned = "".join(pieces)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, tool_calls
