"""Train a small open-weight model to search an inbox, with ART (GRPO + RULER).

The loop, per training step:

1. take a batch of questions (scenarios);
2. for each question run ``rollouts_per_group`` attempts against the *current*
   policy served by vLLM -> one ``TrajectoryGroup`` per question;
3. score each group: RULER asks an LLM judge to rank the attempts relative to
   each other (``--judge ruler``), or keep the verifiable independent reward
   (``--judge none``);
4. ART normalises rewards within each group and applies a GRPO update to the
   LoRA adapter (Unsloth does the training), then hot-swaps the new adapter
   into vLLM for the next step.

Hardware / accounts
-------------------
* A CUDA GPU (a 7B model in 4-bit fits comfortably on 24 GB; use
  ``--base-model Qwen/Qwen2.5-3B-Instruct`` for smaller cards).
* ``--judge ruler`` calls a hosted judge through LiteLLM: set ``OPENAI_API_KEY``
  (default judge ``openai/o4-mini``) or ``OPENROUTER_API_KEY`` and pass e.g.
  ``--judge-model openrouter/openai/o4-mini``.  Point ``--judge-model`` at
  ``ollama/qwen3:32b`` for a fully local judge.
* Optional ``WANDB_API_KEY`` for training curves (ART's LocalBackend logs to
  Weights & Biases when the key is present).

    pip install -r requirements.txt
    cp .env.example .env   # fill in the key(s) you have
    python train.py --steps 30 --groups-per-step 8 --rollouts-per-group 6
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from pathlib import Path
from typing import Any, List

from dotenv import load_dotenv

from inbox.search import InboxDB
from rollout import RolloutConfig, rollout
from scenarios import Scenario, load_scenarios, scenario_batches


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="email-agent-001")
    p.add_argument("--project", default="email-search-agent")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--steps", type=int, default=30, help="total training steps (resumes from the last checkpoint)")
    p.add_argument("--groups-per-step", type=int, default=8, help="questions per step")
    p.add_argument("--rollouts-per-group", type=int, default=6, help="attempts per question")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--judge", choices=["ruler", "none"], default="ruler",
                   help="ruler = relative LLM judge; none = keep the verifiable independent reward")
    p.add_argument("--judge-model", default="openai/o4-mini", help="LiteLLM model string for the RULER judge")
    p.add_argument("--eval-every", type=int, default=5, help="run the validation set every N steps (0 = never)")
    p.add_argument("--eval-size", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--db-path", type=Path, default=Path("data/inbox.sqlite"))
    p.add_argument("--art-path", default=None, help="directory for ART checkpoints/logs (default ./.art)")
    p.add_argument("--debug", action="store_true", help="print the judge's reasoning")
    return p.parse_args()


def build_db(path: Path, seed: int) -> InboxDB:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return InboxDB.open(path)
    return InboxDB.from_generator(seed, path=path)


async def train_step(model: Any, backend: Any, groups: list, lr: float) -> Any:
    """Run one GRPO update, tolerating both ART APIs.

    * openpipe-art >= 0.5: ``backend.train(model, groups, learning_rate=...)`` returns a
      result with ``.metrics`` / ``.step`` that the caller logs.
    * earlier releases: ``model.train(groups, config=art.TrainConfig(...))`` logs internally
      and returns ``None``.
    """
    import art

    if hasattr(model, "train"):
        return await model.train(groups, config=art.TrainConfig(learning_rate=lr))
    return await backend.train(model, groups, learning_rate=lr)


def summarise(trajectories: List[Any]) -> str:
    if not trajectories:
        return "no trajectories"
    acc = statistics.fmean(t.metrics.get("answer_correct", 0) for t in trajectories)
    src = statistics.fmean(t.metrics.get("source_correct", 0) for t in trajectories)
    turns = statistics.fmean(t.metrics.get("num_turns", 0) for t in trajectories)
    indep = statistics.fmean(t.metrics.get("independent_reward", t.reward) for t in trajectories)
    return f"accuracy {acc:.1%} | cited source {src:.1%} | mean turns {turns:.1f} | mean independent reward {indep:+.3f}"


async def main() -> None:
    load_dotenv()
    args = parse_args()

    import art
    from art.local import LocalBackend

    db = build_db(args.db_path, args.seed)
    train_scenarios, val_scenarios = load_scenarios(args.seed)
    config = RolloutConfig(max_turns=args.max_turns)
    print(f"inbox: {db.count()} emails | {len(train_scenarios)} train / {len(val_scenarios)} val scenarios")

    model = art.TrainableModel(name=args.run_name, project=args.project, base_model=args.base_model)
    model._internal_config = art.dev.InternalModelConfig(init_args=art.dev.InitArgs(max_seq_length=args.max_seq_length))
    backend = LocalBackend(path=args.art_path)
    await model.register(backend)

    if args.judge == "ruler":
        from judge import ruler_judge

        async def after_each(group):
            return await ruler_judge(group, judge_model=args.judge_model, debug=args.debug)
    else:
        after_each = None

    start_step = await model.get_step()
    print(f"starting at step {start_step} / {args.steps}")

    for step in range(start_step, args.steps):
        batch: List[Scenario] = scenario_batches(train_scenarios, args.groups_per_step, step)
        groups = await art.gather_trajectory_groups(
            (
                art.TrajectoryGroup(rollout(model, scenario, db, config) for _ in range(args.rollouts_per_group))
                for scenario in batch
            ),
            after_each=after_each,
            pbar_desc=f"step {step} gather",
            max_exceptions=max(1, (args.groups_per_step * args.rollouts_per_group) // 4),
        )
        groups = [g for g in groups if g is not None and len(g.trajectories) > 1]
        if not groups:
            print(f"step {step}: no usable groups (judge failures?) -- skipping update")
            continue

        train_trajs = [t for g in groups for t in g.trajectories]
        print(f"step {step}: {len(groups)} groups | {summarise(train_trajs)}")

        result = await train_step(model, backend, groups, args.lr)
        if result is not None:  # new API: log explicitly
            await model.log(groups, metrics=getattr(result, "metrics", None), step=getattr(result, "step", None), split="train")

        if args.eval_every and (step + 1) % args.eval_every == 0:
            eval_config = RolloutConfig(max_turns=args.max_turns, temperature=0.0)
            val_trajs = await art.gather_trajectories(
                (rollout(model, s, db, eval_config) for s in val_scenarios[: args.eval_size]),
                pbar_desc=f"step {step} val",
                max_exceptions=args.eval_size,
            )
            val_trajs = [t for t in val_trajs if not isinstance(t, BaseException)]
            await model.log(val_trajs, split="val")
            print(f"step {step} validation: {summarise(val_trajs)}")

    print("done.  Checkpoints and logs are under", backend._path if hasattr(backend, "_path") else "./.art")


if __name__ == "__main__":
    asyncio.run(main())
