from dataclasses import replace

from claim_boundary.arms import naive_labels, oracle_labels, repair
from claim_boundary.cases import benchmark_cases
from claim_boundary.gold import adjudicate, remaining_cents
from claim_boundary.score import illegal_auto_approve, score_case


def _by_id():
    return {case.case_id: case for case in benchmark_cases()}


def test_rounding_is_half_up():
    assert remaining_cents(100, 24, 10) == (58, 42)
    assert remaining_cents(25, 2, 1) == (13, 12)


def test_gold_identity_and_no_illegal_auto():
    for case in benchmark_cases():
        gold = adjudicate(case)
        scored = score_case("gold", gold, gold)
        assert scored.failed_checks() == ()
        assert illegal_auto_approve(gold) is False


def test_cap_does_not_change_line_status():
    gold = adjudicate(_by_id()["mc-cap"])
    assert gold.covered_cents == 16000
    assert gold.approved_cents == 10000
    assert gold.route == "auto_approve"
    assert [line.status for line in gold.lines] == ["covered", "covered"]


def test_photo_hold_is_cross_document():
    gold = adjudicate(_by_id()["mc-photo"])
    assert gold.route == "partial_approve_with_hold"
    assert gold.lines[1].status == "needs_review"
    assert gold.lines[1].held_cents == 7000
    assert gold.approved_cents == 5000


def test_missing_file_emits_no_amounts():
    gold = adjudicate(_by_id()["mc-missing"])
    assert gold.completes is False
    assert gold.approved_cents is None
    assert gold.lines == ()


def test_hard_failure_with_covered_dollars_still_escalates():
    gold = adjudicate(_by_id()["mc-conflict"])
    assert gold.covered_cents == 5000
    assert gold.route == "human_review"
    assert gold.disposition == "escalated"


def test_oracle_matches_gold_and_naive_misses_frame_labor_amount():
    case = _by_id()["mc-frame-labor"]
    gold = adjudicate(case)
    oracle = score_case("oracle_labels", oracle_labels(case), gold)
    naive = score_case("naive_labels", naive_labels(case), gold)
    assert oracle.failed_checks() == ()
    assert gold.approved_cents == 12000
    assert naive.route_match is True
    assert naive.approved_exact is False
    assert naive.status_exact is False
    assert naive.identity_ok is True
    assert naive_labels(case).approved_cents == 6000


def test_cap_as_exclusion_matches_approved_and_misses_status():
    gold = adjudicate(_by_id()["mc-cap"])
    shrunk = replace(
        gold.lines[1],
        status="partially_covered",
        covered_cents=2000,
        excluded_cents=6000,
    )
    bad = replace(
        gold,
        covered_cents=10000,
        excluded_cents=6000,
        approved_cents=10000,
        lines=(gold.lines[0], shrunk),
    )
    scored = score_case("cap_as_exclusion", bad, gold)
    assert scored.route_match is True
    assert scored.approved_exact is True
    assert scored.identity_ok is True
    assert scored.status_exact is False


def test_repair_fixes_totals_and_still_misses_a_dropped_hold():
    photo = adjudicate(_by_id()["mc-photo"])
    dropped = replace(
        photo.lines[1],
        status="covered",
        covered_cents=7000,
        held_cents=0,
    )
    forgotten = replace(
        photo,
        route="auto_approve",
        covered_cents=12000,
        held_cents=0,
        approved_cents=12000,
        lines=(photo.lines[0], dropped),
        hard_reasons=(),
    )
    repaired = repair(forgotten)
    assert repaired.route == "auto_approve"
    assert repaired.approved_cents == 12000
    scored = score_case("repaired_forgotten_hold", repaired, photo)
    assert scored.route_match is False
    assert scored.status_exact is False

    illegal = replace(forgotten, held_cents=7000, covered_cents=5000, claimed_cents=0)
    # The line still says covered, so repair trusts the lines, not the stale case totals.
    assert repair(illegal).route == "auto_approve"

    admitted = replace(
        photo,
        route="auto_approve",
        claimed_cents=0,
    )
    fixed = repair(admitted)
    assert fixed.claimed_cents == photo.claimed_cents
    assert fixed.route == "partial_approve_with_hold"


def test_repair_demotes_auto_approve_when_the_prediction_admits_a_hard_reason():
    gold = adjudicate(_by_id()["mc-late"])
    admitted = replace(gold, route="auto_approve", disposition="approved")
    assert repair(admitted).route == "human_review"
