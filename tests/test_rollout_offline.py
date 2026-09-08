import asyncio
import statistics

from inbox.search import InboxDB
from judge import group_advantages, heuristic_judge, heuristic_score
from mock_policy import MockModel
from rollout import RolloutConfig, answer_matches, is_dont_know, rollout
from scenarios import load_scenarios
from trajectory_compat import TrajectoryGroup


def test_answer_matching_rules():
    assert answer_matches("$1,240.50", ["$1,240.50"])
    assert answer_matches("1240.50", ["$1,240.50", "$1240.50"])
    assert answer_matches("Seat 14C", ["14C"])
    assert answer_matches("The invoice number is INV-2024-0117.", ["INV-2024-0117"])
    assert not answer_matches("14", ["14C"])
    assert not answer_matches("I don't know", ["14C"])
    assert not answer_matches("", ["14C"])
    assert is_dont_know("I don't know") and is_dont_know("Not found in the inbox") and not is_dont_know("14C")


def _run(model, scenarios, db, n=1, **cfg):
    config = RolloutConfig(**cfg)

    async def go():
        return await asyncio.gather(*(rollout(model, s, db, config) for s in scenarios for _ in range(n)))

    return asyncio.run(go())


def test_perfect_policy_is_always_right_and_cites_sources():
    db = InboxDB.from_generator()
    train, val = load_scenarios()
    model = MockModel(db, val, skill=1.0, seed=1)
    trajs = _run(model, val, db)
    assert all(t.metrics["answer_correct"] for t in trajs)
    assert all(t.metrics["source_correct"] for t in trajs)
    assert all(t.reward > 1.0 for t in trajs)
    # Transcript shape: system, user, then alternating assistant choice / tool message.
    msgs = trajs[0].messages()
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert [m["role"] for m in msgs[2:]] == ["assistant", "tool"] * (len(msgs[2:]) // 2)
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "search_inbox"
    assert msgs[-2]["tool_calls"][0]["function"]["name"] == "return_final_answer"


def test_weak_policy_is_worse_and_rewards_are_bounded():
    db = InboxDB.from_generator()
    _, val = load_scenarios()
    weak = _run(MockModel(db, val, skill=0.1, seed=2), val, db)
    strong = _run(MockModel(db, val, skill=0.9, seed=2), val, db)
    acc = lambda ts: statistics.fmean(t.metrics["answer_correct"] for t in ts)  # noqa: E731
    assert acc(weak) < acc(strong)
    for t in weak + strong:
        assert -1.3 <= t.reward <= 1.2
        assert t.metrics["num_turns"] <= 10
        assert t.metrics["attempted_answer"] in (0, 1)


def test_turn_limit_is_enforced():
    db = InboxDB.from_generator()
    _, val = load_scenarios()
    trajs = _run(MockModel(db, val[:5], skill=0.5, seed=3), val[:5], db, max_turns=2)
    assert all(t.metrics["num_turns"] <= 2 for t in trajs)


def test_heuristic_judge_and_advantages():
    db = InboxDB.from_generator()
    _, val = load_scenarios()
    scenario = val[0]
    model = MockModel(db, [scenario], skill=0.5, seed=4)
    trajs = _run(model, [scenario], db, n=8)
    group = heuristic_judge(TrajectoryGroup(trajs))
    scores = [t.reward for t in group.trajectories]
    assert all(0.0 <= s <= 1.0 for s in scores)
    # Correct attempts must outscore incorrect ones.
    correct = [t.reward for t in group.trajectories if t.metrics["answer_correct"]]
    wrong = [t.reward for t in group.trajectories if not t.metrics["answer_correct"]]
    if correct and wrong:
        assert min(correct) > max(wrong)
    advs = group_advantages(scores)
    assert len(advs) == len(scores)
    assert abs(sum(advs)) < 1e-6 or len(set(scores)) == 1
    assert group_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]
    assert 0.0 <= heuristic_score(trajs[0]) <= 1.0
