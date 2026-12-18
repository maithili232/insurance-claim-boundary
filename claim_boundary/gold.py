"""Deterministic adjudication. The model is not called from here."""

from __future__ import annotations

from .model import Case, Line, LineDecision, Prediction
from .policy import POLICIES, Policy


def remaining_cents(gross_cents: int, scheduled_months: int, age_months: int) -> tuple[int, int]:
    """Return (covered, excluded) using half-up division on positive amounts."""
    if age_months >= scheduled_months:
        return 0, gross_cents
    remaining = scheduled_months - age_months
    covered = (gross_cents * remaining + scheduled_months // 2) // scheduled_months
    return covered, gross_cents - covered


def adjudicate(case: Case) -> Prediction:
    """Apply the case's certificate. Line labels are trusted; dollars and the route are not."""
    policy = POLICIES[case.policy_id]
    if case.missing_file:
        return Prediction(
            case_id=case.case_id,
            completes=False,
            route="human_review",
            disposition="escalated",
            limit_cents=case.limit_cents,
            claimed_cents=None,
            covered_cents=None,
            excluded_cents=None,
            held_cents=None,
            approved_cents=None,
            lines=(),
            hard_reasons=("missing_file",),
            error="registered file missing",
        )

    reasons: list[str] = []
    if case.limit_conflict:
        reasons.append("limit_conflict")
    if not case.in_period:
        reasons.append("outside_period")
    if case.notice_days > policy.notice_limit_days:
        reasons.append("late_notice")

    decisions = tuple(_value_line(policy, case, line, reasons) for line in case.lines)
    covered = sum(line.covered_cents for line in decisions)
    excluded = sum(line.excluded_cents for line in decisions)
    held = sum(line.held_cents for line in decisions)
    claimed = sum(line.gross_cents for line in case.lines)
    if claimed != covered + excluded + held:
        raise RuntimeError(f"{case.case_id} broke claimed = covered + excluded + held")

    approved = min(covered, case.limit_cents)
    if reasons or covered == 0:
        route, disposition = "human_review", "escalated"
    elif held > 0:
        route, disposition = "partial_approve_with_hold", "approved"
    else:
        route, disposition = "auto_approve", "approved"

    return Prediction(
        case_id=case.case_id,
        completes=True,
        route=route,
        disposition=disposition,
        limit_cents=case.limit_cents,
        claimed_cents=claimed,
        covered_cents=covered,
        excluded_cents=excluded,
        held_cents=held,
        approved_cents=approved,
        lines=decisions,
        hard_reasons=tuple(reasons),
    )


def _value_line(policy: Policy, case: Case, line: Line, reasons: list[str]) -> LineDecision:
    if line.category not in policy.categories:
        raise ValueError(f"unknown category {line.category}")
    gross = line.gross_cents
    if line.category == "unresolved":
        reasons.append("unresolved_line")
        return _decision(line, 0, 0, gross)
    if line.category in policy.excluded:
        return _decision(line, 0, gross, 0)
    if line.category not in policy.eligible:
        raise ValueError(f"category {line.category} is neither eligible nor excluded")
    needs_photo = line.component == policy.photo_component and not case.photo_included
    if line.record != "paid" or needs_photo:
        return _decision(line, 0, 0, gross)
    covered, excluded = _apply_service_life(policy, line)
    return _decision(line, covered, excluded, 0)


def _apply_service_life(policy: Policy, line: Line) -> tuple[int, int]:
    scheduled = policy.schedule_months.get(line.component or "")
    if scheduled is None or line.age_months is None:
        return line.gross_cents, 0
    return remaining_cents(line.gross_cents, scheduled, line.age_months)


def _decision(line: Line, covered: int, excluded: int, held: int) -> LineDecision:
    if covered + excluded + held != line.gross_cents:
        raise RuntimeError(f"line {line.index} buckets do not sum to gross")
    return LineDecision(
        index=line.index,
        category=line.category,
        component=line.component,
        status=_status(covered, excluded, held),
        gross_cents=line.gross_cents,
        covered_cents=covered,
        excluded_cents=excluded,
        held_cents=held,
    )


def _status(covered: int, excluded: int, held: int) -> str:
    if held:
        return "needs_review"
    if covered == 0:
        return "excluded"
    if excluded == 0:
        return "covered"
    return "partially_covered"
