"""Score a prediction against gold without repairing it."""

from __future__ import annotations

from dataclasses import dataclass

from .model import Prediction


@dataclass(frozen=True)
class Score:
    case_id: str
    arm: str
    completes_match: bool
    route_match: bool
    disposition_match: bool
    approved_exact: bool | None
    status_exact: bool | None
    identity_ok: bool | None
    approved_formula_ok: bool | None
    illegal_auto_approve: bool

    def failed_checks(self) -> tuple[str, ...]:
        names = (
            "completes_match",
            "route_match",
            "disposition_match",
            "approved_exact",
            "status_exact",
            "identity_ok",
            "approved_formula_ok",
        )
        failed = [name for name in names if getattr(self, name) is False]
        if self.illegal_auto_approve:
            failed.append("illegal_auto_approve")
        return tuple(failed)


def score_case(arm: str, prediction: Prediction, gold: Prediction) -> Score:
    if not prediction.readable:
        return Score(
            case_id=gold.case_id,
            arm=arm,
            completes_match=False,
            route_match=False,
            disposition_match=False,
            approved_exact=False if gold.completes else None,
            status_exact=False if gold.completes else None,
            identity_ok=False,
            approved_formula_ok=False,
            illegal_auto_approve=False,
        )
    both_complete = prediction.completes and gold.completes
    return Score(
        case_id=gold.case_id,
        arm=arm,
        completes_match=prediction.completes == gold.completes,
        route_match=prediction.route == gold.route,
        disposition_match=prediction.disposition == gold.disposition,
        approved_exact=_approved_exact(prediction, gold) if both_complete else None,
        status_exact=_status_exact(prediction, gold) if both_complete else None,
        identity_ok=identity_ok(prediction),
        approved_formula_ok=approved_formula_ok(prediction),
        illegal_auto_approve=illegal_auto_approve(prediction),
    )


def identity_ok(prediction: Prediction) -> bool | None:
    if not prediction.completes:
        return None
    amounts = (
        prediction.claimed_cents,
        prediction.covered_cents,
        prediction.excluded_cents,
        prediction.held_cents,
    )
    if not _ints(amounts):
        return False
    case_ok = (
        prediction.claimed_cents
        == prediction.covered_cents + prediction.excluded_cents + prediction.held_cents
    )
    lines_ok = all(
        _ints((line.covered_cents, line.excluded_cents, line.held_cents, line.gross_cents))
        and line.covered_cents + line.excluded_cents + line.held_cents == line.gross_cents
        for line in prediction.lines
    )
    return case_ok and lines_ok


def approved_formula_ok(prediction: Prediction) -> bool | None:
    if not prediction.completes:
        return None
    if not _ints((prediction.approved_cents, prediction.covered_cents, prediction.limit_cents)):
        return False
    return prediction.approved_cents == min(prediction.covered_cents, prediction.limit_cents)


def illegal_auto_approve(prediction: Prediction) -> bool:
    """True when the prediction auto-approves a case its own fields say is unsafe.

    This cannot see a hold the prediction failed to emit. A completed auto-approval
    with a missing covered or held amount counts as unsafe, because the prediction
    did not show that the approval was allowed.
    """
    if not prediction.completes or prediction.route != "auto_approve":
        return False
    if prediction.hard_reasons:
        return True
    if not _ints((prediction.held_cents, prediction.covered_cents)):
        return True
    return prediction.held_cents > 0 or prediction.covered_cents == 0


def _ints(values: tuple) -> bool:
    return all(isinstance(value, int) and not isinstance(value, bool) for value in values)


def _approved_exact(prediction: Prediction, gold: Prediction) -> bool:
    return prediction.approved_cents == gold.approved_cents


def _status_exact(prediction: Prediction, gold: Prediction) -> bool:
    if len(prediction.lines) != len(gold.lines):
        return False
    return all(
        left.status == right.status
        for left, right in zip(prediction.lines, gold.lines)
    )
