"""Tool definitions (OpenAI function-calling schema) and the dispatcher that
executes them against an ``InboxDB``.

Three tools, exactly as in the original email-research agent:

- ``search_inbox``        keyword search, returns hits (id / date / sender / subject / snippet)
- ``read_email``          fetch one email by id
- ``return_final_answer`` terminate the episode with an answer and its source ids

Everything the model sees comes back as a JSON string in a ``tool`` message, so
the same code path serves a real model behind vLLM and the offline mock policy.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from inbox.search import InboxDB

MAX_SEARCH_RESULTS = 10

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_inbox",
            "description": (
                "Search the user's inbox. All keywords must appear in the subject or body. "
                "Returns up to max_results hits with message_id, date, sender, subject and a snippet. "
                "Use specific keywords (names, months, product words) rather than whole sentences."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "1-5 distinctive keywords; every keyword must match.",
                    },
                    "sender": {"type": "string", "description": "Optional substring of the sender address or name."},
                    "date_from": {"type": "string", "description": "Optional lower bound, YYYY-MM-DD."},
                    "date_to": {"type": "string", "description": "Optional upper bound, YYYY-MM-DD."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH_RESULTS, "default": 5},
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_email",
            "description": "Read the full content of one email given its message_id from a search result.",
            "parameters": {
                "type": "object",
                "properties": {"message_id": {"type": "string"}},
                "required": ["message_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "return_final_answer",
            "description": (
                "Finish the task. Give the shortest exact answer to the user's question and the message_ids "
                "of the emails that support it. If the answer cannot be found, answer \"I don't know\"."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer", "sources"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}


class ToolError(Exception):
    pass


def execute_tool(db: InboxDB, name: str, arguments: Any) -> str:
    """Run one tool call and return the JSON string the model will see."""
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            raise ToolError(f"arguments are not valid JSON: {exc}") from exc
    else:
        args = dict(arguments or {})

    if name == "search_inbox":
        keywords = args.get("keywords")
        if not keywords:
            raise ToolError("search_inbox requires a non-empty 'keywords' list")
        hits = db.search_inbox(
            keywords,
            sender=args.get("sender") or None,
            date_from=args.get("date_from") or None,
            date_to=args.get("date_to") or None,
            max_results=int(args.get("max_results") or 5),
        )
        return json.dumps({"results": [h.as_dict() for h in hits], "count": len(hits)})

    if name == "read_email":
        message_id = str(args.get("message_id", "")).strip()
        email = db.read_email(message_id)
        if email is None:
            raise ToolError(f"no email with message_id {message_id!r}")
        return json.dumps(email)

    if name == "return_final_answer":
        # Nothing to execute -- the rollout loop terminates on this call.  Echo
        # the arguments back so the transcript is self-contained.
        return json.dumps({"answer": args.get("answer", ""), "sources": args.get("sources", [])})

    raise ToolError(f"unknown tool {name!r}")
