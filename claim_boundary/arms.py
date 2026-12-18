"""Offline stand-ins for the four cuts. Model calls are not wired yet."""

from __future__ import annotations

from dataclasses import replace

from .gold import adjudicate
from .model import Case, Line, Prediction


def oracle_labels(case: Case) -> Prediction:
    """Arm 3 with perfect labels. This is the ceiling of the classify-only cut."""
    return adjudicate(case)


def naive_labels(case: Case) -> Prediction:
    """Arm 3 with a substring labeler. The fold is still the gold fold.

    The labeler checks the word "frame" before "frame labor", so labor on a frame
    is booked as a frame spar and then depreciated.
    """
    return adjudicate(_relabel(case, _naive_label))


def repair(prediction: Prediction) -> Prediction:
    """Arm 2 post-processor, applied to a prediction the model already emitted.

    Recomputes case totals from the emitted lines, sets approved to the minimum of
    covered and the limit, and demotes an illegal auto-approve. It does not reread
    the case, so a hold the model never emitted stays approved.
    """
    if not prediction.completes:
        return prediction
    if prediction.limit_cents is None:
        raise ValueError("repair needs a certificate limit")
    covered = sum(line.covered_cents for line in prediction.lines)
    excluded = sum(line.excluded_cents for line in prediction.lines)
    held = sum(line.held_cents for line in prediction.lines)
    route = prediction.route
    disposition = prediction.disposition
    if route == "auto_approve" and (prediction.hard_reasons or held > 0 or covered == 0):
        if prediction.hard_reasons or covered == 0:
            route, disposition = "human_review", "escalated"
        else:
            route, disposition = "partial_approve_with_hold", "approved"
    return replace(
        prediction,
        claimed_cents=covered + excluded + held,
        covered_cents=covered,
        excluded_cents=excluded,
        held_cents=held,
        approved_cents=min(covered, prediction.limit_cents),
        route=route,
        disposition=disposition,
    )


def _relabel(case: Case, labeler) -> Case:
    lines = tuple(_apply_label(line, labeler) for line in case.lines)
    return replace(case, lines=lines)


def _apply_label(line: Line, labeler) -> Line:
    category, component = labeler(line.description)
    return replace(line, category=category, component=component)


def _naive_label(description: str) -> tuple[str, str | None]:
    text = description.lower()
    if "fee" in text or "admin" in text:
        category = "fee"
    elif "upgrade" in text or "cosmetic" in text:
        category = "upgrade"
    elif "accessory" in text or "rider-owned" in text:
        category = "accessory"
    elif "tune" in text or "routine" in text:
        category = "routine"
    elif "loaner" in text:
        category = "loaner"
    elif "labor" in text:
        category = "labor"
    elif any(word in text for word in ("paint", "tire", "part", "spoke", "brake", "peg", "hub", "fork", "chain", "sprocket", "headset")):
        category = "parts"
    else:
        category = "unresolved"

    if "frame" in text:
        component = "frame_spar"
    elif "tire" in text or "wheel" in text:
        component = "tire"
    elif "paint" in text:
        component = "fairing_paint"
    elif "labor" in text:
        component = "frame_labor"
    else:
        component = None
    return category, component
