"""Seed separation and durable reservations without historical artifacts."""

import pytest
import seed_ledger as ledger


@pytest.fixture
def local_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "OUT", tmp_path)
    monkeypatch.setattr(
        ledger, "native_headers", lambda seeds: {int(s): "same" if s in (100, 200) else f"G{s}" for s in seeds}
    )
    ledger.store(dict(history=[100], lineages=["same"], runs={}, banks={}))
    return tmp_path


def test_numeric_and_canonical_overlap(local_ledger):
    with pytest.raises(ValueError, match="overlaps prior"):
        ledger.check_training_seeds({100})
    with pytest.raises(ValueError, match="canonical"):
        ledger.check_training_seeds({200})
    assert ledger.check_training_seeds({300}) == {300: "G300"}


def test_pending_bank_and_run_reservations(local_ledger):
    ledger.reserve(300, 310, {}, "bank", bank_output=True)
    with pytest.raises(ValueError, match="overlaps"):
        ledger.reserve(305, 306, {}, "eval")
    ledger.reserve(400, 402, {300: "G300"}, "run")
    ledger.reserve(400, 404, {300: "G300"}, "run", True)
    with pytest.raises(ValueError, match="overlaps"):
        ledger.reserve(403, 404, {}, "eval")
    with pytest.raises(ValueError, match="belongs"):
        ledger.reserve(400, 405, {300: "G300"}, "other", True)
    assert ledger.load()["runs"]["400"]["seed_range"] == [400, 404]


def test_existing_reservations_need_no_native_replay(local_ledger, monkeypatch):
    ledger.reserve(300, 310, {}, "bank", bank_output=True)
    ledger.reserve(400, 402, {300: "G300"}, "run")
    calls = []

    def headers(seeds):
        calls.append(set(seeds))
        return {s: f"G{s}" for s in seeds}

    monkeypatch.setattr(ledger, "native_headers", headers)
    ledger.reserve(400, 404, {300: "G300"}, "run", True)
    assert calls == [{300, 402, 403}]
    assert ledger.load()["runs"]["400"]["groups"]["400"] == "G400"


def test_recorded_shop_plan_stops_at_public_reveal_and_preserves_order():
    from night.review_plans import N, recorded_plan

    buy, sell, end, reorder, open_pack = (
        N.index(name) for name in ("BUY_0", "SELL_JOKER_0", "END_SHOP", "REORDER_JOKERS", "OPEN_0")
    )
    tape = [[buy, -1, -1], [reorder, 2, 0], [sell, -1, -1], [open_pack, -1, -1], [end, -1, -1]]
    assert recorded_plan(tape, 0) == ((buy, ()), (reorder, (2, 0)), (sell, ()), (open_pack, ()))
    assert recorded_plan(tape, 0, limit=3) is None
    assert recorded_plan(tape, 4) == ((end, ()),)
