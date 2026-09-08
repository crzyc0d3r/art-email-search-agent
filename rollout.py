"""The rollout: one complete attempt by the agent at one scenario.

This is the function ART calls many times per training step.  It is written
against the OpenAI chat-completions interface only, so the *same* code drives

- the model being trained (served by vLLM through ``model.openai_client()``),
- any hosted comparison model (``evaluate.py --model gpt-4o-mini``), and
- the offline mock policy used for tests and the CPU demo.

Episode structure
-----------------
system prompt + question
    -> model emits tool calls (search_inbox / read_email) and gets JSON results
    -> ... up to ``max_turns`` times ...
    -> model calls return_final_answer (or runs out of turns)

The trajectory records every message and every model choice (so the trainer
can compute log-probabilities on exactly the tokens the model produced), plus
metrics and an *independent reward* computed from verifiable facts:

    correct answer                       +1.0
    ... and the right source email cited +0.2
    honest "I don't know"                 0.0
    wrong answer (hallucination)         -1.0
    no answer before the turn limit      -0.5
    every turn used                      -turn_penalty   (efficiency pressure)

During RL training that reward is typically *replaced* by a RULER score --
a judge ranks all attempts at the same question against each other -- and the
independent reward is kept as ``metrics["independent_reward"]`` for monitoring.
Both signals are available so the two can be compared.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from inbox.corpus import OWNER_EMAIL, OWNER_NAME, TODAY
from inbox.search import InboxDB
from scenarios import Scenario
from tools import TOOL_SCHEMAS, ToolError, execute_tool
from trajectory_compat import Trajectory

SYSTEM_PROMPT = """You are an email research assistant working for {owner_name} <{owner_email}>.
Today's date is {today}. The inbox covers roughly the first half of 2024.

Answer the user's question using ONLY information found in their inbox, via the tools:
- search_inbox: pass 1-5 distinctive keywords (names, months, product words). All keywords must match, so start specific and drop keywords if you get no results.
- read_email: open a message_id from a search result before relying on its contents.
- return_final_answer: finish with the shortest exact answer (a number, code, date, name or place) and the message_ids you used.

You have at most {max_turns} turns. If the answer is not in the inbox, call return_final_answer with "I don't know" - never guess."""


@dataclass
class RolloutConfig:
    max_turns: int = 10
    max_completion_tokens: int = 400
    temperature: float = 1.0
    turn_penalty: float = 0.02
    # Metadata key under which the reference answer is stored so a judge with
    # access to metadata (or a human reading logs) can see it.
    verbose: bool = False


# ---------------------------------------------------------------------------
# Answer checking
# ---------------------------------------------------------------------------
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_answer(text: str) -> str:
    return _NON_ALNUM.sub(" ", str(text).lower().replace(",", "")).strip()


def answer_matches(prediction: str, accepted: Sequence[str]) -> bool:
    pred = normalise_answer(prediction)
    if not pred or "don t know" in pred or "dont know" in pred:
        return False
    for ref in accepted:
        r = normalise_answer(ref)
        if not r:
            continue
        # Accept exact matches and predictions that contain the reference
        # (e.g. "Seat 14C" for "14C"), but not the reverse for short refs.
        if pred == r or (r in pred and len(pred) <= len(r) + 40):
            return True
    return False


def is_dont_know(prediction: str) -> bool:
    p = normalise_answer(prediction)
    return "don t know" in p or "dont know" in p or "not found" in p or "unable to find" in p


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------
def build_initial_messages(scenario: Scenario, config: RolloutConfig) -> List[Dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                owner_name=OWNER_NAME, owner_email=OWNER_EMAIL, today=TODAY.isoformat(), max_turns=config.max_turns
            ),
        },
        {"role": "user", "content": scenario.question},
    ]


async def rollout(model: Any, scenario: Scenario, db: InboxDB, config: Optional[RolloutConfig] = None) -> Trajectory:
    """Run one episode.  ``model`` must provide ``openai_client()`` and ``get_inference_name()``."""
    config = config or RolloutConfig()
    traj = Trajectory(
        messages_and_choices=build_initial_messages(scenario, config),
        tools=TOOL_SCHEMAS,
        metadata=scenario.as_metadata(),
        reward=0.0,
    )
    m = traj.metrics
    m.update({"num_turns": 0, "num_searches": 0, "num_reads": 0, "tool_errors": 0,
              "found_source_in_search": 0, "read_source": 0, "attempted_answer": 0,
              "ran_out_of_turns": 0, "answered_without_tool": 0})

    client = model.openai_client()
    final: Optional[Dict[str, Any]] = None

    for turn in range(1, config.max_turns + 1):
        m["num_turns"] = turn
        response = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=traj.messages(),
            tools=TOOL_SCHEMAS,
            temperature=config.temperature,
            max_completion_tokens=config.max_completion_tokens,
        )
        choice = response.choices[0]
        traj.messages_and_choices.append(choice)

        tool_calls = list(choice.message.tool_calls or [])
        if not tool_calls:
            # A bare text reply is treated as the final answer (without sources).
            final = {"answer": choice.message.content or "", "sources": []}
            m["answered_without_tool"] = 1
            break

        finished = False
        for tc in tool_calls:
            name, raw_args = tc.function.name, tc.function.arguments
            if config.verbose:
                print(f"  turn {turn}: {name}({raw_args})")
            try:
                result = execute_tool(db, name, raw_args)
                if name == "search_inbox":
                    m["num_searches"] += 1
                    ids = [h["message_id"] for h in json.loads(result)["results"]]
                    if scenario.source_message_id in ids:
                        m["found_source_in_search"] = 1
                elif name == "read_email":
                    m["num_reads"] += 1
                    if json.loads(result).get("message_id") == scenario.source_message_id:
                        m["read_source"] = 1
                elif name == "return_final_answer":
                    parsed = json.loads(result)
                    final = {"answer": str(parsed.get("answer", "")), "sources": [str(s) for s in parsed.get("sources", [])]}
                    finished = True
            except ToolError as exc:
                m["tool_errors"] += 1
                result = json.dumps({"error": str(exc)})
                traj.log(f"tool error on {name}: {exc}")
            traj.messages_and_choices.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            if finished:
                break
        if finished:
            break
    else:
        m["ran_out_of_turns"] = 1

    score_trajectory(traj, scenario, final, config)
    return traj


def score_trajectory(traj: Trajectory, scenario: Scenario, final: Optional[Dict[str, Any]], config: RolloutConfig) -> float:
    """Fill in outcome metrics and the independent (verifiable) reward."""
    m = traj.metrics
    answer = final["answer"] if final else ""
    sources = final["sources"] if final else []
    m["attempted_answer"] = int(final is not None)
    m["answer_correct"] = int(answer_matches(answer, scenario.accepted_answers()))
    m["said_dont_know"] = int(bool(final) and is_dont_know(answer))
    m["source_correct"] = int(scenario.source_message_id in sources)
    traj.metadata["final_answer"] = answer

    if final is None:
        reward = -0.5
    elif m["answer_correct"]:
        reward = 1.0 + (0.2 if m["source_correct"] else 0.0)
    elif m["said_dont_know"]:
        reward = 0.0
    else:
        reward = -1.0
    reward -= config.turn_penalty * m["num_turns"]
    traj.reward = round(reward, 4)
    m["independent_reward"] = traj.reward
    return traj.reward
