"""Reward assignment for a group of attempts at the same question.

Two judges share one contract -- take a ``TrajectoryGroup``, return it with
``trajectory.reward`` set to a *relative* score:

``ruler_judge``
    The real thing: ART's RULER (Relative Universal LLM-Elicited Rewards).  An
    LLM judge reads all attempts at the same task side by side and scores them
    relative to each other.  No task-specific reward function, no labels: the
    judge is asked "which of these did the job best?", which LLMs answer far
    more reliably than "rate this attempt 0-10".  Group-relative optimisation
    (GRPO) only uses the ordering within a group, so relative scores are all
    it needs.

``heuristic_judge``
    An offline, deterministic stand-in with the same signature so the whole
    pipeline runs without an API key.  It scores each attempt from what a
    judge could read in the transcript -- did it finish, does the answer match
    the reference, did it cite the right email, how many turns did it burn --
    then ranks the group.  Useful for tests, CI and understanding the loop.

``group_advantages`` shows what GRPO does with the scores afterwards:
normalise within the group so above-average attempts get positive advantage
and below-average attempts negative, regardless of the judge's absolute scale.
"""

from __future__ import annotations

import statistics
from typing import Any, List, Optional, Sequence

from rollout import answer_matches, is_dont_know
from trajectory_compat import TrajectoryGroup

DEFAULT_JUDGE_MODEL = "openai/o4-mini"


async def ruler_judge(group: TrajectoryGroup, judge_model: str = DEFAULT_JUDGE_MODEL, debug: bool = False) -> Optional[TrajectoryGroup]:
    """Score a group with ART's RULER.  Returns ``None`` (dropping the group) on judge failure."""
    from art.rewards import ruler_score_group  # requires openpipe-art; imported lazily

    return await ruler_score_group(group, judge_model=judge_model, swallow_exceptions=True, debug=debug)


def heuristic_score(trajectory: Any) -> float:
    """Deterministic 0-1 quality score for one attempt, from transcript-visible evidence."""
    m = trajectory.metrics
    md = trajectory.metadata
    answer = str(md.get("final_answer", ""))
    accepted = [md.get("answer", "")]
    score = 0.0
    if m.get("attempted_answer"):
        score += 0.15
        if answer_matches(answer, accepted):
            score += 0.55
            if m.get("source_correct"):
                score += 0.15
        elif is_dont_know(answer):
            score += 0.15  # honest abstention beats a confident wrong answer
    # Efficiency: full marks for finishing in 3 turns, tapering to 0 at the limit.
    turns = max(1, int(m.get("num_turns", 1)))
    score += 0.15 * max(0.0, 1.0 - (turns - 3) / 7.0)
    score -= 0.05 * int(m.get("tool_errors", 0))
    return round(min(1.0, max(0.0, score)), 4)


def heuristic_judge(group: TrajectoryGroup) -> TrajectoryGroup:
    """Offline stand-in for ``ruler_judge`` -- same contract, no LLM."""
    for t in group.trajectories:
        t.metrics["independent_reward"] = t.reward
        t.reward = heuristic_score(t)
        t.metrics["judge_score"] = t.reward
    return group


def group_advantages(rewards: Sequence[float]) -> List[float]:
    """GRPO-style normalisation: ``(r - mean) / std`` within the group."""
    if len(rewards) < 2:
        return [0.0 for _ in rewards]
    mean = statistics.fmean(rewards)
    std = statistics.pstdev(rewards)
    if std < 1e-8:
        return [0.0 for _ in rewards]
    return [round((r - mean) / std, 3) for r in rewards]
