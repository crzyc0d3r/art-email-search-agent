from inbox.corpus import generate_inbox
from inbox.search import InboxDB
from scenarios import load_scenarios
from tools import ToolError, execute_tool


def test_generator_is_deterministic_and_facts_point_at_real_emails():
    emails_a, facts_a = generate_inbox(seed=3)
    emails_b, facts_b = generate_inbox(seed=3)
    assert [e.message_id for e in emails_a] == [e.message_id for e in emails_b]
    assert [f.answer for f in facts_a] == [f.answer for f in facts_b]
    ids = {e.message_id for e in emails_a}
    assert all(f.source_message_id in ids for f in facts_a)
    assert len(facts_a) > 100 and len(emails_a) > len({f.source_message_id for f in facts_a})


def test_every_fact_answer_is_in_its_source_email():
    emails, facts = generate_inbox()
    by_id = {e.message_id: e for e in emails}
    for f in facts:
        text = by_id[f.source_message_id].as_text()
        assert any(a in text for a in [f.answer, *f.aliases]), f.question


def test_search_finds_source_with_hint_keywords_and_filters_work():
    emails, facts = generate_inbox()
    db = InboxDB.build(emails)
    found = 0
    for f in facts:
        hits = db.search_inbox(f.hint_keywords, max_results=10)
        found += int(f.source_message_id in {h.message_id for h in hits})
    assert found / len(facts) > 0.9

    hits = db.search_inbox("flight", sender="skyline")
    assert hits and all("skyline" in h.sender for h in hits)
    hits = db.search_inbox(["invoice"], date_from="2024-03-01", date_to="2024-03-31")
    assert hits and all(h.date.startswith("2024-03") for h in hits)
    assert db.search_inbox([]) == []
    assert db.search_inbox(["zzzznotaword"]) == []


def test_like_fallback_matches_fts_results():
    emails, _ = generate_inbox()
    db = InboxDB.build(emails)
    if not db.fts_enabled:
        return
    fts_ids = {h.message_id for h in db.search_inbox(["Northwind", "March"], max_results=25)}
    db.fts_enabled = False
    like_ids = {h.message_id for h in db.search_inbox(["Northwind", "March"], max_results=25)}
    assert fts_ids == like_ids


def test_tool_dispatch_and_errors():
    db = InboxDB.from_generator()
    out = execute_tool(db, "search_inbox", '{"keywords": ["Sam", "party"]}')
    assert '"results"' in out and "m0" in out
    email = execute_tool(db, "read_email", {"message_id": "m0001"})
    assert '"subject"' in email
    for bad in (("read_email", {"message_id": "nope"}), ("search_inbox", {}), ("search_inbox", "{not json"), ("teleport", {})):
        try:
            execute_tool(db, *bad)
        except ToolError:
            continue
        raise AssertionError(f"expected ToolError for {bad}")


def test_scenario_split_is_stratified_and_disjoint():
    train, val = load_scenarios()
    assert train and val
    assert not ({s.id for s in train} & {s.id for s in val})
    # Every category with at least two questions contributes to validation.
    from collections import Counter

    counts = Counter(s.category for s in train + val)
    val_categories = {s.category for s in val}
    assert all(cat in val_categories for cat, n in counts.items() if n >= 2)
