"""Turn the inbox's known facts into training / validation scenarios.

A *scenario* is one task for the agent: a natural-language question whose
answer is a specific value inside exactly one email.  Because the corpus
generator records which email carries which fact, every scenario comes with a
reference answer and the id of the source email, which is what makes the
final reward verifiable (and lets the RULER judge be told what "correct" means).

The split is deterministic and stratified by fact category so that the
validation set exercises every kind of question.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from inbox.corpus import Fact, facts_by_category, generate_inbox


@dataclass
class Scenario:
    id: str
    question: str
    answer: str
    source_message_id: str
    aliases: List[str] = field(default_factory=list)
    category: str = ""
    hint_keywords: List[str] = field(default_factory=list)  # mock-policy only, never shown to the model

    def accepted_answers(self) -> List[str]:
        return [self.answer, *self.aliases]

    def as_metadata(self) -> Dict[str, str]:
        return {
            "scenario_id": self.id,
            "question": self.question,
            "answer": self.answer,
            "source_message_id": self.source_message_id,
            "category": self.category,
        }


def _to_scenario(idx: int, f: Fact) -> Scenario:
    return Scenario(
        id=f"s{idx:03d}",
        question=f.question,
        answer=f.answer,
        source_message_id=f.source_message_id,
        aliases=list(f.aliases),
        category=f.category,
        hint_keywords=list(f.hint_keywords),
    )


def load_scenarios(seed: int = 0, val_fraction: float = 0.25) -> Tuple[List[Scenario], List[Scenario]]:
    """Return ``(train, val)`` scenario lists for the inbox generated with ``seed``."""
    _, facts = generate_inbox(seed)
    scenarios = [_to_scenario(i, f) for i, f in enumerate(facts)]
    rng = random.Random(seed)
    train: List[Scenario] = []
    val: List[Scenario] = []
    for _, group in sorted(facts_by_category(facts).items()):
        ids = {f.question for f in group}
        members = [s for s in scenarios if s.question in ids]
        rng.shuffle(members)
        n_val = max(1, round(len(members) * val_fraction)) if len(members) > 1 else 0
        val.extend(members[:n_val])
        train.extend(members[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def scenario_batches(scenarios: Sequence[Scenario], batch_size: int, step: int) -> List[Scenario]:
    """Deterministic rolling window over the scenario list for training step ``step``."""
    if not scenarios:
        return []
    start = (step * batch_size) % len(scenarios)
    doubled = list(scenarios) * 2
    return doubled[start : start + batch_size]


if __name__ == "__main__":
    train, val = load_scenarios()
    print(f"{len(train)} train / {len(val)} val scenarios")
    for s in val[:5]:
        print(f"[{s.category}] {s.question}\n    -> {s.answer}  (source {s.source_message_id})")
