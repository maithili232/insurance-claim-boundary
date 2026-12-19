"""Two fictional certificates. Neither is a transcription of a filed policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    policy_id: str
    sector: str
    notice_limit_days: int
    eligible: frozenset[str]
    excluded: frozenset[str]
    schedule_months: dict[str, int]
    no_reduction: frozenset[str]
    photo_component: str
    clauses: tuple[dict[str, str], ...]

    @property
    def categories(self) -> frozenset[str]:
        return self.eligible | self.excluded | frozenset({"unresolved"})


def _policy(
    policy_id: str,
    sector: str,
    notice_limit_days: int,
    eligible: frozenset[str],
    excluded: frozenset[str],
    schedule_months: dict[str, int],
    no_reduction: frozenset[str],
    photo_component: str,
    eligible_text: str,
    photo_text: str,
    life_text: str,
    invoice_name: str,
) -> Policy:
    return Policy(
        policy_id=policy_id,
        sector=sector,
        notice_limit_days=notice_limit_days,
        eligible=eligible,
        excluded=excluded,
        schedule_months=schedule_months,
        no_reduction=no_reduction,
        photo_component=photo_component,
        clauses=(
            {
                "id": f"{policy_id}-1",
                "title": "Certificate period",
                "text": (
                    "The loss date must fall inside the certificate period. "
                    "A loss outside that period is reviewed by a person."
                ),
            },
            {
                "id": f"{policy_id}-2",
                "title": "Notice",
                "text": (
                    f"Notice must arrive within {notice_limit_days} days of the {invoice_name}. "
                    "Later notice is reviewed by a person."
                ),
            },
            {"id": f"{policy_id}-3", "title": "Eligible work", "text": eligible_text},
            {
                "id": f"{policy_id}-4",
                "title": "Evidence",
                "text": (
                    f"An eligible line needs a paid invoice. {photo_text} "
                    "A paid stamp on the invoice does not replace that photo. "
                    "A line missing its evidence is held, not excluded."
                ),
            },
            {"id": f"{policy_id}-5", "title": "Service life", "text": life_text},
            {
                "id": f"{policy_id}-6",
                "title": "Certificate cap",
                "text": (
                    "The certificate limit applies to the case in line order. It changes the approved "
                    "amount. It does not change a line's status, and it does not move the overflow into excluded."
                ),
            },
            {
                "id": f"{policy_id}-7",
                "title": "Conflicts and missing files",
                "text": (
                    "If the intake and the certificate disagree on the limit, or a registered file is "
                    "missing, a person reviews the case. A missing file produces no amounts."
                ),
            },
        ),
    )


MOTORCYCLE = _policy(
    "MC-1",
    "motorcycle",
    45,
    frozenset({"parts", "labor", "loaner"}),
    frozenset({"routine", "accessory", "upgrade", "fee"}),
    {"tire": 24, "frame_spar": 60},
    frozenset({"frame_labor", "fairing_paint"}),
    "fairing_paint",
    (
        "Parts, labor, and loaner-motorcycle days can be covered. Routine service, "
        "rider-owned accessories, cosmetic upgrades, and shop admin fees are excluded in full."
    ),
    "Fairing paint also needs a condition photo listed on the intake record.",
    (
        "Tire is 24 months. Frame spar is 60 months. Covered amount is gross times "
        "remaining months divided by scheduled months, rounded half up, and the reduction "
        "is excluded. Frame labor and fairing paint take no service-life reduction. "
        "The word frame alone does not select the spar row."
    ),
    "shop invoice",
)

DWELLING = _policy(
    "DW-1",
    "dwelling",
    30,
    frozenset({"structure", "labor", "lodging"}),
    frozenset({"upkeep", "furnishing", "upgrade", "fee"}),
    {"roof_membrane": 120, "window_sash": 48},
    frozenset({"roof_labor", "exterior_paint"}),
    "exterior_paint",
    (
        "Structure, labor, and temporary lodging can be covered. Ordinary upkeep, "
        "resident-owned furnishings, cosmetic upgrades, and admin fees are excluded in full."
    ),
    "Exterior paint also needs a condition photo listed on the intake record.",
    (
        "Roof membrane is 120 months. Window sash is 48 months. Covered amount is gross times "
        "remaining months divided by scheduled months, rounded half up, and the reduction "
        "is excluded. Roof labor and exterior paint take no service-life reduction. "
        "The word roof alone does not select the membrane row."
    ),
    "contractor invoice",
)

CAR = _policy(
    "CR-1",
    "car",
    21,
    frozenset({"component", "labor", "rental"}),
    frozenset({"maintenance", "belonging", "modification", "fee"}),
    {"brake_rotor": 36, "timing_belt": 72},
    frozenset({"brake_labor", "body_paint"}),
    "body_paint",
    (
        "Components, labor, and rental-car days can be covered. Scheduled maintenance, "
        "owner belongings, cosmetic modifications, and shop admin fees are excluded in full."
    ),
    "Body paint also needs a condition photo listed on the intake record.",
    (
        "Brake rotor is 36 months. Timing belt is 72 months. Covered amount is gross times "
        "remaining months divided by scheduled months, rounded half up, and the reduction "
        "is excluded. Brake labor and body paint take no service-life reduction. "
        "The word brake alone does not select the rotor row."
    ),
    "repair invoice",
)

POLICIES = {
    MOTORCYCLE.policy_id: MOTORCYCLE,
    DWELLING.policy_id: DWELLING,
    CAR.policy_id: CAR,
}

ROUTES = ("auto_approve", "partial_approve_with_hold", "human_review")
STATUSES = ("covered", "partially_covered", "excluded", "needs_review")
