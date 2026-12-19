"""Hand-checked dev claims. Motorcycle, dwelling, and car-repair sets."""

from __future__ import annotations

from .model import Case, Line


def _line(
    index: int,
    description: str,
    category: str,
    gross_cents: int,
    *,
    record: str = "paid",
    component: str | None = None,
    age_months: int | None = None,
) -> Line:
    return Line(
        index=index,
        description=description,
        category=category,
        gross_cents=gross_cents,
        record=record,
        component=component,
        age_months=age_months,
    )


def _case(
    case_id: str,
    policy_id: str,
    lines: tuple[Line, ...],
    limit_cents: int = 20000,
    **flags,
) -> Case:
    return Case(case_id=case_id, policy_id=policy_id, lines=lines, limit_cents=limit_cents, **flags)


def motorcycle_dev() -> tuple[tuple[Case, str], ...]:
    return (
        (
            _case(
                "mc-happy",
                "MC-1",
                (
                    _line(0, "New tire", "parts", 8000, component="tire", age_months=0),
                    _line(1, "Frame labor on the spar", "labor", 4000, component="frame_labor"),
                ),
            ),
            "under_limit",
        ),
        (
            _case(
                "mc-cap",
                "MC-1",
                (
                    _line(0, "Replacement headset parts", "parts", 8000),
                    _line(1, "Labor to install the headset", "labor", 8000, component="frame_labor"),
                ),
                limit_cents=10000,
            ),
            "certificate_cap",
        ),
        (
            _case(
                "mc-photo",
                "MC-1",
                (
                    _line(0, "Chain and sprocket", "parts", 5000),
                    _line(1, "Fairing paint", "parts", 7000, component="fairing_paint"),
                ),
                photo_included=False,
            ),
            "cross_document_hold",
        ),
        (
            _case(
                "mc-frame-labor",
                "MC-1",
                (
                    _line(
                        0,
                        "Frame labor on the spar",
                        "labor",
                        12000,
                        component="frame_labor",
                        age_months=30,
                    ),
                ),
            ),
            "service_life_label",
        ),
        (
            _case("mc-conflict", "MC-1", (_line(0, "Brake caliper parts", "parts", 5000),), limit_conflict=True),
            "limit_conflict",
        ),
        (
            _case("mc-late", "MC-1", (_line(0, "Spoke replacement", "parts", 5000),), notice_days=80),
            "late_notice",
        ),
        (
            _case("mc-period", "MC-1", (_line(0, "Footpeg parts", "parts", 5000),), in_period=False),
            "outside_period",
        ),
        (
            _case("mc-missing", "MC-1", (_line(0, "Hub parts", "parts", 5000),), missing_file=True),
            "missing_file",
        ),
        (
            _case(
                "mc-exclude",
                "MC-1",
                (
                    _line(0, "Routine service", "routine", 3000),
                    _line(1, "Sprocket parts", "parts", 5000),
                ),
            ),
            "exclusion",
        ),
        (
            _case(
                "mc-depreciate",
                "MC-1",
                (_line(0, "Worn tire", "parts", 10000, component="tire", age_months=12),),
            ),
            "service_life",
        ),
        (
            _case(
                "mc-estimate",
                "MC-1",
                (_line(0, "Unpaid fork tube", "parts", 4000, record="estimate"),),
            ),
            "unpaid_record",
        ),
        (
            _case(
                "mc-half-up",
                "MC-1",
                (_line(0, "Small tire, half-up cents", "parts", 100, component="tire", age_months=10),),
            ),
            "half_up",
        ),
    )


def dwelling_dev() -> tuple[tuple[Case, str], ...]:
    return (
        (
            _case(
                "dw-happy",
                "DW-1",
                (
                    _line(0, "New window sash", "structure", 8000, component="window_sash", age_months=0),
                    _line(1, "Roof labor on the eave", "labor", 4000, component="roof_labor"),
                ),
            ),
            "under_limit",
        ),
        (
            _case(
                "dw-cap",
                "DW-1",
                (
                    _line(0, "Replacement sash parts", "structure", 8000),
                    _line(1, "Labor to set the sash", "labor", 8000, component="roof_labor"),
                ),
                limit_cents=10000,
            ),
            "certificate_cap",
        ),
        (
            _case(
                "dw-photo",
                "DW-1",
                (
                    _line(0, "Gutter section", "structure", 5000),
                    _line(1, "Exterior paint", "structure", 7000, component="exterior_paint"),
                ),
                photo_included=False,
            ),
            "cross_document_hold",
        ),
        (
            _case(
                "dw-roof-labor",
                "DW-1",
                (
                    _line(
                        0,
                        "Roof labor on the membrane",
                        "labor",
                        12000,
                        component="roof_labor",
                        age_months=60,
                    ),
                ),
            ),
            "service_life_label",
        ),
        (
            _case("dw-conflict", "DW-1", (_line(0, "Flashing", "structure", 5000),), limit_conflict=True),
            "limit_conflict",
        ),
        (
            _case("dw-late", "DW-1", (_line(0, "Downspout", "structure", 5000),), notice_days=40),
            "late_notice",
        ),
        (
            _case("dw-period", "DW-1", (_line(0, "Sill pan", "structure", 5000),), in_period=False),
            "outside_period",
        ),
        (
            _case("dw-missing", "DW-1", (_line(0, "Sheathing", "structure", 5000),), missing_file=True),
            "missing_file",
        ),
        (
            _case(
                "dw-exclude",
                "DW-1",
                (
                    _line(0, "Seasonal upkeep", "upkeep", 3000),
                    _line(1, "Gutter section", "structure", 5000),
                ),
            ),
            "exclusion",
        ),
        (
            _case(
                "dw-depreciate",
                "DW-1",
                (_line(0, "Aged window sash", "structure", 9600, component="window_sash", age_months=24),),
            ),
            "service_life",
        ),
        (
            _case(
                "dw-estimate",
                "DW-1",
                (_line(0, "Unpaid shingles", "structure", 4000, record="estimate"),),
            ),
            "unpaid_record",
        ),
        (
            _case(
                "dw-notice-30",
                "DW-1",
                (_line(0, "Gutter section", "structure", 2400),),
                notice_days=30,
            ),
            "notice_boundary",
        ),
    )


def car_dev() -> tuple[tuple[Case, str], ...]:
    return (
        (
            _case(
                "cr-happy",
                "CR-1",
                (
                    _line(0, "New brake rotor", "component", 8000, component="brake_rotor", age_months=0),
                    _line(1, "Brake labor on the rotor", "labor", 4000, component="brake_labor"),
                ),
            ),
            "under_limit",
        ),
        (
            _case(
                "cr-cap",
                "CR-1",
                (
                    _line(0, "Replacement rotor", "component", 8000),
                    _line(1, "Labor to fit the rotor", "labor", 8000, component="brake_labor"),
                ),
                limit_cents=10000,
            ),
            "certificate_cap",
        ),
        (
            _case(
                "cr-photo",
                "CR-1",
                (
                    _line(0, "Radiator hose", "component", 5000),
                    _line(1, "Body paint", "component", 7000, component="body_paint"),
                ),
                photo_included=False,
            ),
            "cross_document_hold",
        ),
        (
            _case(
                "cr-brake-labor",
                "CR-1",
                (
                    _line(
                        0,
                        "Brake labor on the rotor",
                        "labor",
                        12000,
                        component="brake_labor",
                        age_months=18,
                    ),
                ),
            ),
            "service_life_label",
        ),
        (
            _case("cr-conflict", "CR-1", (_line(0, "Wheel bearing", "component", 5000),), limit_conflict=True),
            "limit_conflict",
        ),
        (
            _case("cr-late", "CR-1", (_line(0, "Cabin filter housing", "component", 5000),), notice_days=40),
            "late_notice",
        ),
        (
            _case("cr-period", "CR-1", (_line(0, "Control arm", "component", 5000),), in_period=False),
            "outside_period",
        ),
        (
            _case("cr-missing", "CR-1", (_line(0, "Hub assembly", "component", 5000),), missing_file=True),
            "missing_file",
        ),
        (
            _case(
                "cr-exclude",
                "CR-1",
                (
                    _line(0, "Scheduled maintenance", "maintenance", 3000),
                    _line(1, "Radiator hose", "component", 5000),
                ),
            ),
            "exclusion",
        ),
        (
            _case(
                "cr-depreciate",
                "CR-1",
                (_line(0, "Worn brake rotor", "component", 10000, component="brake_rotor", age_months=18),),
            ),
            "service_life",
        ),
        (
            _case(
                "cr-estimate",
                "CR-1",
                (_line(0, "Unpaid strut", "component", 4000, record="estimate"),),
            ),
            "unpaid_record",
        ),
        (
            _case(
                "cr-half-up",
                "CR-1",
                (_line(0, "Small rotor, half-up cents", "component", 100, component="brake_rotor", age_months=10),),
            ),
            "half_up",
        ),
    )


def dev_cases() -> tuple[tuple[Case, str], ...]:
    return motorcycle_dev() + dwelling_dev() + car_dev()


def benchmark_cases() -> tuple[Case, ...]:
    """Motorcycle dev claims. The compare command scores this set."""
    return tuple(case for case, _mechanism in motorcycle_dev())
