"""The one tool-calling format V4 trains and evaluates on (docs/14 §3.5).

Tools are listed as JSON in the System turn. A call is
    <tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>
(several calls = several blocks), and results come back in a Tool turn as
    <tool_result>...</tool_result>
which is never scored. The tags are plain text, so the 49,152-token vocabulary is unchanged.
"""

from __future__ import annotations

import json
import re

BASE_SYSTEM = "You are Kestrel-Nano, a small AI assistant made by MalxTech."
CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _tool_json(t) -> str:
    if isinstance(t, str):
        try:
            t = json.loads(t)
        except Exception:
            return t.strip()
    return json.dumps(t, ensure_ascii=False)


def tools_system(tools, base: str = BASE_SYSTEM) -> str:
    lines = "\n".join(_tool_json(t) for t in tools)
    return (f"{base}\n\nYou can call these tools:\n<tools>\n{lines}\n</tools>\n"
            'To call a tool, reply with <tool_call>{"name": <tool name>, "arguments": <JSON '
            "object>}</tool_call>. Use one block per call. If no tool fits, answer directly "
            "or ask for the missing details.")


def call_text(calls) -> str:
    """calls: [(name, arguments_dict)] -> the assistant's tool-call text."""
    return "\n".join(f"<tool_call>{json.dumps({'name': n, 'arguments': a}, ensure_ascii=False)}</tool_call>"
                     for n, a in calls)


def result_text(content) -> str:
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return f"<tool_result>{content.strip()}</tool_result>"


def parse_calls(text: str):
    """[(name, arguments)] from model output; malformed JSON blocks are skipped."""
    out = []
    for m in CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            out.append((str(obj["name"]), args if isinstance(args, dict) else {}))
    return out


def chat_ids(tok, turns, eot=None):
    """Token ids for (role, content) turns exactly as scripts/prepare_sft_v3.encode_scored
    builds them (head and content tokenized separately), ending with an open
    'Assistant:' head when the last turn is not the Assistant's."""
    ids = []
    for i, (role, content) in enumerate(turns):
        head = f"{role}: " if i == 0 else f"\n\n{role}: "
        ids += tok.encode(head).ids + tok.encode(content).ids
    return ids


def open_assistant(tok, turns):
    """Context ids for scoring/generating the next Assistant turn."""
    return chat_ids(tok, turns) + tok.encode("\n\nAssistant: ").ids
