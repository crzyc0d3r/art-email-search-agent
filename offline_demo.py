"""End-to-end dry run of the training data path on a CPU, with no API keys.

It runs the *real* rollout loop and tools against the synthetic inbox, using
the scripted mock policy in place of a language model and the heuristic judge
in place of RULER, then prints what one GRPO step would see: for every
question, a group of attempts, their independent rewards, their relative judge
scores, and the normalised advantages that decide which attempts get
reinforced.

    python offline_demo.py                      # default: 4 questions x 4 attempts, skill 0.6
    python offline_demo.py --skill 0.9 --groups 6 --rollouts 6
    python offline_demo.py --compare            # show the signal separating weak vs strong policies
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
from typing import List

from inbox.search import InboxDB
from judge import group_advantages, heuristic_judge
from mock_policy import MockModel
from rollout import RolloutConfig, rollout
from scenarios import Scenario, load_scenarios
from trajectory_compat import HAVE_ART, TrajectoryGroup


async def gather_groups(model: MockModel, scenarios: List[Scenario], db: InboxDB, rollouts: int, config: RolloutConfig):
    groups = []
    for s in scenarios:
        trajs = await asyncio.gather(*(rollout(model, s, db, config) for _ in range(rollouts)))
        groups.append(heuristic_judge(TrajectoryGroup(trajs)))
    return groups


def print_group(scenario: Scenario, group) -> None:
    print("=" * 96)
    print(f"Q: {scenario.question}")
    print(f"   reference answer: {scenario.answer!r}   source: {scenario.source_message_id}")
    rewards = [t.reward for t in group.trajectories]
    advs = group_advantages(rewards)
    print(f"{'#':>2} {'turns':>5} {'srch':>4} {'read':>4} {'ok':>3} {'src':>3} {'indep':>7} {'judge':>6} {'adv':>7}  answer")
    for i, (t, a) in enumerate(zip(group.trajectories, advs), 1):
        m = t.metrics
        print(f"{i:>2} {m['num_turns']:>5} {m['num_searches']:>4} {m['num_reads']:>4} "
              f"{'Y' if m['answer_correct'] else '.':>3} {'Y' if m['source_correct'] else '.':>3} "
              f"{m['independent_reward']:>7.2f} {t.reward:>6.2f} {a:>+7.2f}  {t.metadata.get('final_answer', '')[:40]!r}")


async def run(args: argparse.Namespace) -> None:
    db = InboxDB.from_generator(args.seed)
    train, val = load_scenarios(args.seed)
    scenarios = train[: args.groups]
    config = RolloutConfig(max_turns=args.max_turns)
    print(f"inbox: {db.count()} emails ({'FTS5' if db.fts_enabled else 'LIKE fallback'}), "
          f"{len(train)} train / {len(val)} val scenarios, ART installed: {HAVE_ART}")

    if args.compare:
        print("\nAccuracy of the scripted policy at different skill levels on the validation questions "
              "(the independent reward must separate these for RL to have a gradient to climb):")
        for skill in (0.2, 0.5, 0.8, 1.0):
            model = MockModel(db, val, skill=skill, seed=args.seed)
            trajs = await asyncio.gather(*(rollout(model, s, db, config) for s in val))
            acc = statistics.fmean(t.metrics["answer_correct"] for t in trajs)
            rew = statistics.fmean(t.reward for t in trajs)
            halluc = statistics.fmean(int(t.metrics["attempted_answer"] and not t.metrics["answer_correct"] and not t.metrics["said_dont_know"]) for t in trajs)
            turns = statistics.fmean(t.metrics["num_turns"] for t in trajs)
            print(f"  skill={skill:.1f}: accuracy {acc:6.1%} | hallucination {halluc:6.1%} | mean reward {rew:+.3f} | mean turns {turns:.1f}")
        return

    model = MockModel(db, train, skill=args.skill, seed=args.seed)
    groups = await gather_groups(model, scenarios, db, args.rollouts, config)
    for s, g in zip(scenarios, groups):
        print_group(s, g)

    all_trajs = [t for g in groups for t in g.trajectories]
    acc = statistics.fmean(t.metrics["answer_correct"] for t in all_trajs)
    print("=" * 96)
    print(f"{len(all_trajs)} trajectories in {len(groups)} groups | accuracy {acc:.1%} | "
          f"mean independent reward {statistics.fmean(t.metrics['independent_reward'] for t in all_trajs):+.3f}")
    print("Positive advantages are the attempts GRPO pushes the policy towards; negative ones it pushes away from.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", type=int, default=4, help="number of questions (trajectory groups)")
    p.add_argument("--rollouts", type=int, default=4, help="attempts per question")
    p.add_argument("--skill", type=float, default=0.6, help="mock policy competence in [0, 1]")
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", action="store_true", help="accuracy vs. skill on the validation set")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
