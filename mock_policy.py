"""A scripted, OpenAI-compatible stand-in for the language model.

``MockModel`` exposes the two methods the rollout needs from an ART model --
``openai_client()`` and ``get_inference_name()`` -- and its client returns real
``openai`` response objects, so ``rollout()`` runs unchanged and the resulting
trajectories are valid ART trajectories.

The policy is deliberately imperfect.  A ``skill`` knob in ``[0, 1]`` controls
how often it makes the right move at each decision point (search with good
keywords, open the right email, report the value it read), which yields a
spread of good and bad attempts at the same question -- exactly the situation
a group-relative judge and GRPO are designed for.  It is NOT a learning agent;
it exists so the environment, tools, reward logic and judge plumbing can be
exercised on a laptop.
"""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

try:  # openai >= 1.99 splits tool-call types; older versions have one class
    from openai.types.chat import ChatCompletionMessageFunctionToolCall as _ToolCall
    from openai.types.chat.chat_completion_message_function_tool_call import Function as _Function
except ImportError:  # pragma: no cover
    from openai.types.chat import ChatCompletionMessageToolCall as _ToolCall  # type: ignore
    from openai.types.chat.chat_completion_message_tool_call import Function as _Function  # type: ignore

from inbox.search import InboxDB
from scenarios import Scenario

_VALUE_PATTERN = re.compile(r"\$[\d,]+\.\d{2}|INV-\d{4}-\d+|\b[A-Z]{6}\b|\b\d{1,2}:\d{2} [AP]M\b|\b1Z\d{9,10}\b|\b\d{11,12}\b|\bH\d{6}\b|\bSK\d{3}\b|\b\d{1,2}[A-F]\b")
_STOPWORDS = {"what", "is", "the", "on", "from", "for", "of", "to", "in", "which", "when", "who", "how", "much",
              "does", "was", "were", "did", "a", "an", "and", "at", "by", "with", "being", "held", "per", "do",
              "should", "after", "that", "it", "s", "2024"}


class MockModel:
    def __init__(self, db: InboxDB, scenarios: Sequence[Scenario], skill: float = 0.6, seed: int = 0) -> None:
        self.db = db
        self.skill = float(skill)
        self.rng = random.Random(seed)
        self._by_question: Dict[str, Scenario] = {s.question: s for s in scenarios}
        self._client = _MockClient(self)

    # --- the two methods rollout() needs ---------------------------------
    def openai_client(self) -> "_MockClient":
        return self._client

    def get_inference_name(self) -> str:
        return f"mock-policy(skill={self.skill})"

    # --- decision logic -----------------------------------------------------
    def decide(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Return ``{"tool": name, "args": {...}}`` or ``{"text": ...}`` for the next turn."""
        question = next((m["content"] for m in messages if m.get("role") == "user"), "")
        scenario = self._by_question.get(question)
        history = _summarise_history(messages)
        turns_used = history["assistant_turns"]
        max_turns = _max_turns_from_system_prompt(messages)
        lucky = lambda: self.rng.random() < self.skill  # noqa: E731

        # Last turn coming up: must answer with whatever we have.
        must_answer = turns_used >= max_turns - 1

        # 1) Nothing searched yet -> search.
        if not history["searches"] and not must_answer:
            if scenario and lucky():
                keywords = list(scenario.hint_keywords)
            else:
                words = [w for w in re.findall(r"[A-Za-z0-9$'-]+", question) if w.lower() not in _STOPWORDS]
                keywords = self.rng.sample(words, k=min(len(words), self.rng.randint(1, 3))) if words else ["email"]
            return {"tool": "search_inbox", "args": {"keywords": keywords, "max_results": 5}}

        last_results = history["last_results"]
        read_ids = history["read_ids"]

        # 2) We have read something -> answer from it (correctly if it is the source and we are skilled).
        if read_ids:
            last_read = history["last_read"]
            body = (last_read or {}).get("body", "") + " " + (last_read or {}).get("subject", "")
            is_source = scenario is not None and (last_read or {}).get("message_id") == scenario.source_message_id
            if is_source and self.rng.random() < 0.5 + 0.5 * self.skill:
                return {"tool": "return_final_answer", "args": {"answer": scenario.answer, "sources": [scenario.source_message_id]}}
            if not is_source and not must_answer and lucky() and last_results:
                # Skilled move: realise this was the wrong email and open another candidate.
                candidates = [r for r in last_results if r["message_id"] not in read_ids]
                if candidates:
                    pick = _prefer_source(candidates, scenario, self.rng, self.skill)
                    return {"tool": "read_email", "args": {"message_id": pick}}
            if not is_source and not must_answer and self.rng.random() < 0.3:
                return {"tool": "return_final_answer", "args": {"answer": "I don't know", "sources": []}}
            # Hallucinate: report some value-looking string from the email we did read.
            values = _VALUE_PATTERN.findall(body)
            guess = self.rng.choice(values) if values else "unknown"
            return {"tool": "return_final_answer", "args": {"answer": guess, "sources": list(read_ids)[-1:]}}

        # 3) We have search results but read nothing -> read one.
        if last_results and not must_answer:
            pick = _prefer_source(last_results, scenario, self.rng, self.skill)
            return {"tool": "read_email", "args": {"message_id": pick}}

        # 4) Empty results -> retry with fewer keywords, or give up.
        if not last_results and not must_answer and history["searches"] < 3:
            prev = history["last_keywords"]
            if len(prev) > 1 and self.rng.random() < 0.5 + 0.5 * self.skill:
                return {"tool": "search_inbox", "args": {"keywords": prev[:-1], "max_results": 5}}
            if scenario and lucky():
                return {"tool": "search_inbox", "args": {"keywords": scenario.hint_keywords, "max_results": 5}}
            return {"tool": "return_final_answer", "args": {"answer": "I don't know", "sources": []}}

        # 5) Out of options: answer from a snippet if any, else abstain.
        if last_results:
            snippet_values = _VALUE_PATTERN.findall(" ".join(r["snippet"] + " " + r["subject"] for r in last_results))
            if snippet_values and self.rng.random() < 0.5:
                return {"tool": "return_final_answer", "args": {"answer": self.rng.choice(snippet_values), "sources": [last_results[0]["message_id"]]}}
        return {"tool": "return_final_answer", "args": {"answer": "I don't know", "sources": []}}


def _prefer_source(results: List[Dict[str, Any]], scenario: Optional[Scenario], rng: random.Random, skill: float) -> str:
    ids = [r["message_id"] for r in results]
    if scenario and scenario.source_message_id in ids and rng.random() < skill:
        return scenario.source_message_id
    return ids[0] if rng.random() < 0.7 else rng.choice(ids)


def _max_turns_from_system_prompt(messages: List[Dict[str, Any]]) -> int:
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    m = re.search(r"at most (\d+) turns", system)
    return int(m.group(1)) if m else 10


def _summarise_history(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Reconstruct what the policy has done so far from the message list."""
    info: Dict[str, Any] = {"assistant_turns": 0, "searches": 0, "last_results": [], "last_keywords": [],
                            "read_ids": [], "last_read": None}
    pending: Dict[str, str] = {}
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            info["assistant_turns"] += 1
            for tc in m.get("tool_calls") or []:
                fn = tc["function"] if isinstance(tc, dict) else tc.function
                name = fn["name"] if isinstance(fn, dict) else fn.name
                args = fn["arguments"] if isinstance(fn, dict) else fn.arguments
                tc_id = tc["id"] if isinstance(tc, dict) else tc.id
                pending[tc_id] = name
                if name == "search_inbox":
                    info["searches"] += 1
                    try:
                        info["last_keywords"] = list(json.loads(args).get("keywords", []))
                    except json.JSONDecodeError:
                        info["last_keywords"] = []
        elif role == "tool":
            name = pending.get(m.get("tool_call_id", ""), "")
            try:
                payload = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                payload = {}
            if name == "search_inbox":
                info["last_results"] = payload.get("results", []) if "error" not in payload else []
            elif name == "read_email" and "message_id" in payload:
                info["read_ids"].append(payload["message_id"])
                info["last_read"] = payload
    return info


class _MockClient:
    """Just enough of ``AsyncOpenAI`` for ``client.chat.completions.create(...)``."""

    def __init__(self, model: MockModel) -> None:
        self.chat = _Chat(model)


class _Chat:
    def __init__(self, model: MockModel) -> None:
        self.completions = _Completions(model)


class _Completions:
    def __init__(self, model: MockModel) -> None:
        self.model = model
        self._counter = 0

    async def create(self, *, model: str, messages: List[Dict[str, Any]], tools: Any = None, **_: Any) -> ChatCompletion:
        self._counter += 1
        decision = self.model.decide(list(messages))
        if "text" in decision:
            message = ChatCompletionMessage(role="assistant", content=decision["text"])
            finish = "stop"
        else:
            call = _ToolCall(
                id=f"call_{self._counter:05d}",
                type="function",
                function=_Function(name=decision["tool"], arguments=json.dumps(decision["args"])),
            )
            message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[call])
            finish = "tool_calls"
        return ChatCompletion(
            id=f"mock-{self._counter}",
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[Choice(index=0, finish_reason=finish, message=message)],
        )
