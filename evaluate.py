"""Measure any OpenAI-compatible model on the validation questions.

Use it to get a baseline for a hosted model before training, to check a
trained checkpoint served by vLLM, or to sanity-check the environment with the
offline mock policy:

    # hosted comparison model (needs OPENAI_API_KEY)
    python evaluate.py --model gpt-4o-mini

    # a vLLM / Ollama / any OpenAI-compatible server
    python evaluate.py --model my-lora --base-url http://localhost:8000/v1 --api-key none

    # no network at all: the scripted policy
    python evaluate.py --mock --skill 0.8

Prints accuracy, hallucination rate (confident wrong answers), abstention rate,
source-citation rate and mean turns, plus a per-category breakdown.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
from collections import defaultdict
from typing import Any, Dict, List

from dotenv import load_dotenv

from inbox.search import InboxDB
from rollout import RolloutConfig, rollout
from scenarios import load_scenarios


class OpenAICompatibleModel:
    """Adapter giving any OpenAI-compatible endpoint the two methods ``rollout()`` needs."""

    def __init__(self, model: str, base_url: str | None, api_key: str | None) -> None:
        from openai import AsyncOpenAI

        self._name = model
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def openai_client(self):
        return self._client

    def get_inference_name(self) -> str:
        return self._name


def report(trajectories: List[Any]) -> None:
    n = len(trajectories)
    acc = statistics.fmean(t.metrics["answer_correct"] for t in trajectories)
    halluc = statistics.fmean(int(t.metrics["attempted_answer"] and not t.metrics["answer_correct"] and not t.metrics["said_dont_know"]) for t in trajectories)
    abstain = statistics.fmean(t.metrics["said_dont_know"] for t in trajectories)
    src = statistics.fmean(t.metrics["source_correct"] for t in trajectories)
    turns = statistics.fmean(t.metrics["num_turns"] for t in trajectories)
    reward = statistics.fmean(t.reward for t in trajectories)
    print(f"\n{n} questions | accuracy {acc:.1%} | hallucination {halluc:.1%} | abstained {abstain:.1%} | "
          f"cited source {src:.1%} | mean turns {turns:.1f} | mean reward {reward:+.3f}")

    per_cat: Dict[str, List[int]] = defaultdict(list)
    for t in trajectories:
        per_cat[t.metadata.get("category", "?")].append(int(t.metrics["answer_correct"]))
    print("\nper category:")
    for cat, vals in sorted(per_cat.items()):
        print(f"  {cat:20s} {statistics.fmean(vals):6.1%}  (n={len(vals)})")


async def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--mock", action="store_true", help="use the offline scripted policy instead of a real model")
    p.add_argument("--skill", type=float, default=0.8, help="mock policy skill")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true", help="print every tool call")
    args = p.parse_args()

    db = InboxDB.from_generator(args.seed)
    _, val = load_scenarios(args.seed)
    val = val[: args.limit]
    config = RolloutConfig(max_turns=args.max_turns, temperature=0.0, verbose=args.verbose)

    if args.mock:
        from mock_policy import MockModel

        model: Any = MockModel(db, val, skill=args.skill, seed=args.seed)
    else:
        model = OpenAICompatibleModel(args.model, args.base_url, args.api_key)

    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(s):
        async with sem:
            return await rollout(model, s, db, config)

    trajectories = await asyncio.gather(*(run_one(s) for s in val))
    for t in trajectories:
        mark = "OK " if t.metrics["answer_correct"] else "-- "
        print(f"{mark}{t.metadata['question'][:70]:70s} -> {t.metadata.get('final_answer', '')[:30]!r} "
              f"(ref {t.metadata['answer']!r}, {t.metrics['num_turns']} turns)")
    report(list(trajectories))


if __name__ == "__main__":
    asyncio.run(main())
