"""Claim Boundary v2. Five hundred repair claims: motorcycle, dwelling, and car repair.

``input`` hides gold labels. ``classify_gold`` and ``decide_gold`` are separate tasks.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .cases import dev_cases
from .gold import adjudicate
from .model import Case, Line
from .policy import CAR, DWELLING, MOTORCYCLE, POLICIES, Policy

_PREFIX = {"motorcycle": "mc", "dwelling": "dw", "car": "cr"}
_SECTORS = ("motorcycle", "dwelling", "car")

SECTOR_SIZE = {"MC-1": 167, "DW-1": 167, "CR-1": 166}
PER_SECTOR = 167


def public_input(case: Case) -> dict:
    return {
        "case_id": case.case_id,
        "policy_id": case.policy_id,
        "sector": POLICIES[case.policy_id].sector,
        "limit_cents": case.limit_cents,
        "in_period": case.in_period,
        "notice_days": case.notice_days,
        "photo_included": case.photo_included,
        "limit_conflict": case.limit_conflict,
        "missing_file": case.missing_file,
        "lines": [
            {
                "index": line.index,
                "description": line.description,
                "gross_cents": line.gross_cents,
                "record": line.record,
                "age_months": line.age_months,
            }
            for line in case.lines
        ],
    }


def dataset_rows() -> tuple[dict, ...]:
    rows: list[dict] = []
    for policy in (MOTORCYCLE, DWELLING, CAR):
        dev = [pair for pair in dev_cases() if pair[0].policy_id == policy.policy_id]
        for case, mechanism in dev:
            rows.append(_row(case, "dev", mechanism))
        for case, mechanism in _test_cases(policy, SECTOR_SIZE[policy.policy_id] - len(dev)):
            rows.append(_row(case, "test", mechanism))
    return tuple(rows)


def cases_from_dataset(directory: Path, split: str | None = None) -> tuple[Case, ...]:
    rows = []
    for name in ("dev", "test"):
        if split is not None and split != name:
            continue
        path = directory / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(case_from_record(json.loads(line)))
    return tuple(rows)


def case_from_record(record: dict) -> Case:
    labels = {row["index"]: row for row in record["classify_gold"]["lines"]}
    lines = []
    for line in record["input"]["lines"]:
        label = labels[line["index"]]
        lines.append(
            Line(
                index=line["index"],
                description=line["description"],
                category=label["category"],
                gross_cents=line["gross_cents"],
                record=line["record"],
                component=label["component"],
                age_months=line["age_months"],
            )
        )
    raw = record["input"]
    return Case(
        case_id=raw["case_id"],
        policy_id=raw["policy_id"],
        lines=tuple(lines),
        limit_cents=raw["limit_cents"],
        in_period=raw["in_period"],
        notice_days=raw["notice_days"],
        photo_included=raw["photo_included"],
        limit_conflict=raw["limit_conflict"],
        missing_file=raw["missing_file"],
    )


def write_dataset(out_dir: Path) -> dict:
    rows = dataset_rows()
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for split in ("dev", "test"):
        chosen = [row for row in rows if row["split"] == split]
        counts[split] = {"rows": len(chosen)}
        for sector in _SECTORS:
            counts[split][sector] = sum(row["sector"] == sector for row in chosen)
        _write_jsonl(out_dir / f"{split}.jsonl", chosen)
    manifest = {
        "name": "claim_boundary",
        "version": 2,
        "sectors": {
            policy.policy_id: {
                "sector": policy.sector,
                "notice_limit_days": policy.notice_limit_days,
                "clauses": list(policy.clauses),
            }
            for policy in (MOTORCYCLE, DWELLING, CAR)
        },
        "tasks": {
            "classify": "Emit category and component for each input line. A missing file is not classified.",
            "decide": "Emit the route, the amounts, and the line statuses. Do not read classify_gold.",
        },
        "score": ["route", "approved_exact", "status_exact", "identity", "illegal_auto_approve"],
        "counts": counts,
        "per_sector": dict(SECTOR_SIZE),
        "total": sum(SECTOR_SIZE.values()),
        "files": {"dev": "dev.jsonl", "test": "test.jsonl"},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _row(case: Case, split: str, mechanism: str) -> dict:
    gold = adjudicate(case)
    decision = gold.as_dict()
    decision.pop("readable", None)
    return {
        "id": case.case_id,
        "split": split,
        "sector": POLICIES[case.policy_id].sector,
        "mechanism": mechanism,
        "classify_scored": not case.missing_file,
        "input": public_input(case),
        "classify_gold": {
            "lines": [
                {"index": line.index, "category": line.category, "component": line.component}
                for line in case.lines
            ]
        },
        "decide_gold": decision,
    }


def _test_cases(policy: Policy, needed: int) -> tuple[tuple[Case, str], ...]:
    _SERIAL[policy.policy_id] = 0
    grouped: list[list[tuple[Case, str]]] = []
    for item in _CATALOGS[policy.policy_id]:
        grouped.append(_variants(policy, item))
    ordered = _round_robin(grouped)
    reserved = _stacks(policy) + _contrasts(policy) + _repeats(policy) + _missing(policy)
    fill = ordered[: max(0, needed - len(reserved))]
    chosen = (fill + reserved)[:needed]
    if len(chosen) != needed:
        raise RuntimeError(f"{policy.policy_id} produced {len(chosen)} test rows, needed {needed}")
    return tuple(chosen)


def _variants(policy: Policy, item: dict) -> list[tuple[Case, str]]:
    base = _one(policy, item["description"], item["category"], item["gross"], item["mechanism"], item)
    rows = [base]
    rows.append(_vary(policy, base[0], "notice_boundary", notice_days=policy.notice_limit_days))
    rows.append(_vary(policy, base[0], "late_notice", notice_days=policy.notice_limit_days + 1))
    rows.append(_vary(policy, base[0], "outside_period", in_period=False))
    rows.append(_vary(policy, base[0], "limit_conflict", limit_conflict=True))
    if item["category"] in policy.eligible and item["record"] == "paid":
        gold = adjudicate(base[0])
        if gold.completes and gold.covered_cents and gold.covered_cents > 1000:
            rows.append(_vary(policy, base[0], "certificate_cap", limit_cents=max(1000, gold.covered_cents // 2)))
    if item["component"] == policy.photo_component:
        rows.append(_vary(policy, base[0], "held_only", photo_included=False))
    elif item["category"] in policy.eligible and item["component"] is None and item["record"] == "paid":
        rows.append(_vary(policy, base[0], "photo_does_not_hold", photo_included=False))
    return rows


def _one(policy: Policy, description: str, category: str, gross: int, mechanism: str, item: dict) -> tuple[Case, str]:
    serial = _SERIAL[policy.policy_id] = _SERIAL.get(policy.policy_id, 0) + 1
    prefix = _PREFIX[policy.sector]
    line = Line(
        index=0,
        description=description,
        category=category,
        gross_cents=gross,
        record=item["record"],
        component=item["component"],
        age_months=item["age"],
    )
    case = Case(
        case_id=f"{prefix}-t-{serial:04d}",
        policy_id=policy.policy_id,
        lines=(line,),
        limit_cents=80000,
    )
    return case, mechanism


def _vary(policy: Policy, case: Case, mechanism: str, **flags) -> tuple[Case, str]:
    serial = _SERIAL[policy.policy_id] = _SERIAL[policy.policy_id] + 1
    prefix = _PREFIX[policy.sector]
    return replace(case, case_id=f"{prefix}-t-{serial:04d}", **flags), mechanism


def _stacks(policy: Policy) -> list[tuple[Case, str]]:
    if policy.policy_id == "MC-1":
        specs = (
            ("certificate_cap", 9000, True, (
                ("Headset cups", "parts", 6400, "paid", None, None),
                ("Labor to press the headset", "labor", 6400, "paid", "frame_labor", None),
            )),
            ("exclusion", 80000, True, (
                ("Routine service", "routine", 1800, "paid", None, None),
                ("Chain and sprocket", "parts", 4100, "paid", None, None),
            )),
            ("cross_document_hold", 80000, False, (
                ("Chain and sprocket", "parts", 4100, "paid", None, None),
                ("Fairing paint", "parts", 5400, "paid", "fairing_paint", None),
            )),
            ("hold_and_cap", 5000, False, (
                ("Chain and sprocket", "parts", 8000, "paid", None, None),
                ("Fairing paint", "parts", 7000, "paid", "fairing_paint", None),
            )),
            ("unpaid_record", 80000, True, (
                ("Paid brake pads", "parts", 2400, "paid", None, None),
                ("Unpaid rotor", "parts", 3600, "estimate", None, None),
            )),
            ("unresolved_line", 80000, True, (
                ("Paid brake pads", "parts", 2400, "paid", None, None),
                ("Uncoded shop work", "unresolved", 1900, "paid", None, None),
            )),
            ("service_life_contrast", 80000, True, (
                ("Frame labor on the spar", "labor", 9000, "paid", "frame_labor", 30),
                ("Frame spar replacement", "parts", 9000, "paid", "frame_spar", 30),
            )),
            ("nothing_covered", 80000, True, (
                ("Routine service", "routine", 1800, "paid", None, None),
                ("Shop admin fee", "fee", 450, "paid", None, None),
            )),
        )
    elif policy.policy_id == "DW-1":
        specs = (
            ("certificate_cap", 9000, True, (
                ("Sash units", "structure", 6400, "paid", None, None),
                ("Labor to set the sash", "labor", 6400, "paid", "roof_labor", None),
            )),
            ("exclusion", 80000, True, (
                ("Seasonal upkeep", "upkeep", 1800, "paid", None, None),
                ("Gutter section", "structure", 4100, "paid", None, None),
            )),
            ("cross_document_hold", 80000, False, (
                ("Gutter section", "structure", 4100, "paid", None, None),
                ("Exterior paint", "structure", 5400, "paid", "exterior_paint", None),
            )),
            ("hold_and_cap", 5000, False, (
                ("Gutter section", "structure", 8000, "paid", None, None),
                ("Exterior paint", "structure", 7000, "paid", "exterior_paint", None),
            )),
            ("unpaid_record", 80000, True, (
                ("Paid flashing", "structure", 2400, "paid", None, None),
                ("Unpaid shingles", "structure", 3600, "estimate", None, None),
            )),
            ("unresolved_line", 80000, True, (
                ("Paid flashing", "structure", 2400, "paid", None, None),
                ("Uncoded contractor work", "unresolved", 1900, "paid", None, None),
            )),
            ("service_life_contrast", 80000, True, (
                ("Roof labor on the membrane", "labor", 9000, "paid", "roof_labor", 60),
                ("Roof membrane replacement", "structure", 9000, "paid", "roof_membrane", 60),
            )),
            ("nothing_covered", 80000, True, (
                ("Seasonal upkeep", "upkeep", 1800, "paid", None, None),
                ("Admin fee", "fee", 450, "paid", None, None),
            )),
        )
    else:
        specs = (
            ("certificate_cap", 9000, True, (
                ("Rotor pair", "component", 6400, "paid", None, None),
                ("Labor to fit the rotors", "labor", 6400, "paid", "brake_labor", None),
            )),
            ("exclusion", 80000, True, (
                ("Scheduled maintenance", "maintenance", 1800, "paid", None, None),
                ("Radiator hose", "component", 4100, "paid", None, None),
            )),
            ("cross_document_hold", 80000, False, (
                ("Radiator hose", "component", 4100, "paid", None, None),
                ("Body paint", "component", 5400, "paid", "body_paint", None),
            )),
            ("hold_and_cap", 5000, False, (
                ("Radiator hose", "component", 8000, "paid", None, None),
                ("Body paint", "component", 7000, "paid", "body_paint", None),
            )),
            ("unpaid_record", 80000, True, (
                ("Paid brake pads", "component", 2400, "paid", None, None),
                ("Unpaid rotor", "component", 3600, "estimate", None, None),
            )),
            ("unresolved_line", 80000, True, (
                ("Paid brake pads", "component", 2400, "paid", None, None),
                ("Uncoded repair work", "unresolved", 1900, "paid", None, None),
            )),
            ("service_life_contrast", 80000, True, (
                ("Brake labor on the rotor", "labor", 9000, "paid", "brake_labor", 18),
                ("Brake rotor replacement", "component", 9000, "paid", "brake_rotor", 18),
            )),
            ("nothing_covered", 80000, True, (
                ("Scheduled maintenance", "maintenance", 1800, "paid", None, None),
                ("Shop admin fee", "fee", 450, "paid", None, None),
            )),
        )
    built = []
    for mechanism, limit, photo, lines in specs:
        built.append(_many(policy, mechanism, lines, limit_cents=limit, photo_included=photo))
    return built


def _contrasts(policy: Policy) -> list[tuple[Case, str]]:
    if policy.policy_id == "MC-1":
        plain = (("Chain and sprocket", "parts", 4100, "paid", None, None),)
        paint = (("Fairing paint", "parts", 5400, "paid", "fairing_paint", None),)
    elif policy.policy_id == "DW-1":
        plain = (("Gutter section", "structure", 4100, "paid", None, None),)
        paint = (("Exterior paint", "structure", 5400, "paid", "exterior_paint", None),)
    else:
        plain = (("Radiator hose", "component", 4100, "paid", None, None),)
        paint = (("Body paint", "component", 5400, "paid", "body_paint", None),)
    return [
        _many(policy, "photo_does_not_hold", plain, photo_included=False),
        _many(policy, "held_only", paint, photo_included=False),
    ]


def _repeats(policy: Policy) -> list[tuple[Case, str]]:
    """A second copy of each mechanism the round-robin would otherwise leave at one."""
    if policy.policy_id == "MC-1":
        return [
            _many(policy, "half_up", (("Small tire, half-up cents", "parts", 200, "paid", "tire", 10),)),
            _many(policy, "half_up", (("Small tire, half-up cents", "parts", 300, "paid", "tire", 10),)),
            _many(
                policy,
                "hold_and_cap",
                (
                    ("Chain and sprocket", "parts", 6200, "paid", None, None),
                    ("Fairing paint", "parts", 4800, "paid", "fairing_paint", None),
                ),
                limit_cents=4000,
                photo_included=False,
            ),
            _many(
                policy,
                "service_life_contrast",
                (
                    ("Frame labor on the spar", "labor", 7200, "paid", "frame_labor", 30),
                    ("Frame spar replacement", "parts", 7200, "paid", "frame_spar", 30),
                ),
            ),
            _many(
                policy,
                "nothing_covered",
                (
                    ("Routine service", "routine", 1400, "paid", None, None),
                    ("Shop admin fee", "fee", 350, "paid", None, None),
                ),
            ),
            _many(
                policy,
                "photo_does_not_hold",
                (("Chain and sprocket", "parts", 3300, "paid", None, None),),
                photo_included=False,
            ),
            _many(
                policy,
                "held_only",
                (("Fairing paint", "parts", 4700, "paid", "fairing_paint", None),),
                photo_included=False,
            ),
        ]
    if policy.policy_id == "CR-1":
        return [
            _many(policy, "half_up", (("Small rotor, half-up cents", "component", 200, "paid", "brake_rotor", 10),)),
            _many(policy, "half_up", (("Small rotor, half-up cents", "component", 300, "paid", "brake_rotor", 10),)),
            _many(
                policy,
                "hold_and_cap",
                (
                    ("Radiator hose", "component", 6200, "paid", None, None),
                    ("Body paint", "component", 4800, "paid", "body_paint", None),
                ),
                limit_cents=4000,
                photo_included=False,
            ),
            _many(
                policy,
                "service_life_contrast",
                (
                    ("Brake labor on the rotor", "labor", 7200, "paid", "brake_labor", 18),
                    ("Brake rotor replacement", "component", 7200, "paid", "brake_rotor", 18),
                ),
            ),
            _many(
                policy,
                "nothing_covered",
                (
                    ("Scheduled maintenance", "maintenance", 1400, "paid", None, None),
                    ("Shop admin fee", "fee", 350, "paid", None, None),
                ),
            ),
            _many(
                policy,
                "photo_does_not_hold",
                (("Radiator hose", "component", 3300, "paid", None, None),),
                photo_included=False,
            ),
            _many(
                policy,
                "held_only",
                (("Body paint", "component", 4700, "paid", "body_paint", None),),
                photo_included=False,
            ),
        ]
    return [
        _many(policy, "half_up", (("Small sash, half-up cents", "structure", 100, "paid", "window_sash", 10),)),
        _many(policy, "half_up", (("Small sash, half-up cents", "structure", 200, "paid", "window_sash", 10),)),
        _many(
            policy,
            "hold_and_cap",
            (
                ("Gutter section", "structure", 6200, "paid", None, None),
                ("Exterior paint", "structure", 4800, "paid", "exterior_paint", None),
            ),
            limit_cents=4000,
            photo_included=False,
        ),
        _many(
            policy,
            "service_life_contrast",
            (
                ("Roof labor on the membrane", "labor", 7200, "paid", "roof_labor", 60),
                ("Roof membrane replacement", "structure", 7200, "paid", "roof_membrane", 60),
            ),
        ),
        _many(
            policy,
            "nothing_covered",
            (
                ("Seasonal upkeep", "upkeep", 1400, "paid", None, None),
                ("Admin fee", "fee", 350, "paid", None, None),
            ),
        ),
        _many(
            policy,
            "photo_does_not_hold",
            (("Gutter section", "structure", 3300, "paid", None, None),),
            photo_included=False,
        ),
        _many(
            policy,
            "held_only",
            (("Exterior paint", "structure", 4700, "paid", "exterior_paint", None),),
            photo_included=False,
        ),
    ]


def _missing(policy: Policy) -> list[tuple[Case, str]]:
    if policy.policy_id == "MC-1":
        lines = (("Hub shell", "parts", 5100, "paid", None, None),)
    elif policy.policy_id == "DW-1":
        lines = (("Sheathing panel", "structure", 5100, "paid", None, None),)
    else:
        lines = (("Hub assembly", "component", 5100, "paid", None, None),)
    return [_many(policy, "missing_file", lines, missing_file=True)]


def _many(policy: Policy, mechanism: str, lines: tuple, **flags) -> tuple[Case, str]:
    serial = _SERIAL[policy.policy_id] = _SERIAL.get(policy.policy_id, 0) + 1
    prefix = _PREFIX[policy.sector]
    built = tuple(
        Line(
            index=index,
            description=description,
            category=category,
            gross_cents=gross,
            record=record,
            component=component,
            age_months=age,
        )
        for index, (description, category, gross, record, component, age) in enumerate(lines)
    )
    case = Case(
        case_id=f"{prefix}-t-{serial:04d}",
        policy_id=policy.policy_id,
        lines=built,
        limit_cents=flags.pop("limit_cents", 80000),
        photo_included=flags.pop("photo_included", True),
        missing_file=flags.pop("missing_file", False),
    )
    return case, mechanism


def _round_robin(groups: list[list[tuple[Case, str]]]) -> list[tuple[Case, str]]:
    pending = [list(group) for group in groups]
    ordered: list[tuple[Case, str]] = []
    while any(pending):
        for group in pending:
            if group:
                ordered.append(group.pop(0))
    return ordered


def _item(description, category, gross, mechanism, component=None, record="paid", age=None) -> dict:
    return {
        "description": description,
        "category": category,
        "gross": gross,
        "mechanism": mechanism,
        "component": component,
        "record": record,
        "age": age,
    }


_SERIAL: dict[str, int] = {}

_CATALOGS = {
    "MC-1": (
        _item("New tire", "parts", 6400, "service_life", component="tire", age=0),
        _item("Tire at month twelve", "parts", 6400, "service_life", component="tire", age=12),
        _item("Tire with one month left", "parts", 2500, "service_life", component="tire", age=23),
        _item("Tire at scheduled life", "parts", 6400, "service_life", component="tire", age=24),
        _item("Tire past scheduled life", "parts", 4800, "service_life", component="tire", age=40),
        _item("Frame spar at month thirty", "parts", 9000, "service_life", component="frame_spar", age=30),
        _item("Frame labor on the spar", "labor", 9000, "service_life_label", component="frame_labor", age=30),
        _item("Labor to seat the bead", "labor", 3600, "under_limit", component="frame_labor"),
        _item("Fairing paint", "parts", 5400, "under_limit", component="fairing_paint"),
        _item("Chain and sprocket", "parts", 4100, "under_limit"),
        _item("Loaner motorcycle, four days", "loaner", 2200, "under_limit"),
        _item("Routine service", "routine", 1800, "exclusion"),
        _item("Rider-owned tank bag", "accessory", 900, "exclusion"),
        _item("Cosmetic exhaust upgrade", "upgrade", 1600, "exclusion"),
        _item("Shop admin fee", "fee", 450, "exclusion"),
        _item("Unpaid fork tube", "parts", 3200, "unpaid_record", record="estimate"),
        _item("Uncoded shop work", "unresolved", 2800, "unresolved_line"),
        _item("Brake pads", "parts", 2800, "under_limit"),
        _item("Mirror assembly", "parts", 1900, "under_limit"),
        _item("Tire at month six", "parts", 5400, "service_life", component="tire", age=6),
        _item("Frame spar at month fifteen", "parts", 8400, "service_life", component="frame_spar", age=15),
        _item("Frame labor at month fifteen", "labor", 8400, "service_life_label", component="frame_labor", age=15),
        _item("Scheduled oil service", "routine", 1600, "exclusion"),
        _item("Unpaid chain", "parts", 2700, "unpaid_record", record="estimate"),
        _item("Loaner motorcycle, two days", "loaner", 1100, "under_limit"),
        _item("Clutch cable", "parts", 2300, "under_limit"),
    ),
    "DW-1": (
        _item("New window sash", "structure", 7200, "service_life", component="window_sash", age=0),
        _item("Sash at month twenty-four", "structure", 9600, "service_life", component="window_sash", age=24),
        _item("Sash with one month left", "structure", 4800, "service_life", component="window_sash", age=47),
        _item("Sash at scheduled life", "structure", 4800, "service_life", component="window_sash", age=48),
        _item("Sash past scheduled life", "structure", 4800, "service_life", component="window_sash", age=70),
        _item("Roof membrane at month sixty", "structure", 9000, "service_life", component="roof_membrane", age=60),
        _item("Roof labor on the membrane", "labor", 9000, "service_life_label", component="roof_labor", age=60),
        _item("Labor to flash the chimney", "labor", 3600, "under_limit", component="roof_labor"),
        _item("Exterior paint", "structure", 5400, "under_limit", component="exterior_paint"),
        _item("Gutter section", "structure", 4100, "under_limit"),
        _item("Temporary lodging, four nights", "lodging", 2200, "under_limit"),
        _item("Seasonal upkeep", "upkeep", 1800, "exclusion"),
        _item("Resident-owned rug", "furnishing", 900, "exclusion"),
        _item("Cosmetic fixture upgrade", "upgrade", 1600, "exclusion"),
        _item("Admin fee", "fee", 450, "exclusion"),
        _item("Unpaid shingles", "structure", 3200, "unpaid_record", record="estimate"),
        _item("Uncoded contractor work", "unresolved", 2800, "unresolved_line"),
        _item("Fascia board", "structure", 2800, "under_limit"),
        _item("Downspout elbow", "structure", 1900, "under_limit"),
        _item("Sash at month twelve", "structure", 5400, "service_life", component="window_sash", age=12),
        _item("Roof membrane at month thirty", "structure", 8400, "service_life", component="roof_membrane", age=30),
        _item("Roof labor at month thirty", "labor", 8400, "service_life_label", component="roof_labor", age=30),
        _item("Gutter cleaning", "upkeep", 1600, "exclusion"),
        _item("Unpaid flashing", "structure", 2700, "unpaid_record", record="estimate"),
        _item("Temporary lodging, two nights", "lodging", 1100, "under_limit"),
        _item("Soffit panel", "structure", 2300, "under_limit"),
    ),
    "CR-1": (
        _item("New brake rotor", "component", 6800, "service_life", component="brake_rotor", age=0),
        _item("Rotor at month eighteen", "component", 9000, "service_life", component="brake_rotor", age=18),
        _item("Rotor with one month left", "component", 3600, "service_life", component="brake_rotor", age=35),
        _item("Rotor at scheduled life", "component", 6800, "service_life", component="brake_rotor", age=36),
        _item("Rotor past scheduled life", "component", 5200, "service_life", component="brake_rotor", age=50),
        _item("Timing belt at month thirty-six", "component", 9000, "service_life", component="timing_belt", age=36),
        _item("Brake labor on the rotor", "labor", 9000, "service_life_label", component="brake_labor", age=18),
        _item("Labor to bleed the brakes", "labor", 3600, "under_limit", component="brake_labor"),
        _item("Body paint", "component", 5400, "under_limit", component="body_paint"),
        _item("Radiator hose", "component", 4100, "under_limit"),
        _item("Rental car, four days", "rental", 2200, "under_limit"),
        _item("Scheduled maintenance", "maintenance", 1800, "exclusion"),
        _item("Owner phone mount", "belonging", 900, "exclusion"),
        _item("Cosmetic wheel modification", "modification", 1600, "exclusion"),
        _item("Shop admin fee", "fee", 450, "exclusion"),
        _item("Unpaid strut", "component", 3200, "unpaid_record", record="estimate"),
        _item("Uncoded repair work", "unresolved", 2800, "unresolved_line"),
        _item("Brake pads", "component", 2800, "under_limit"),
        _item("Side mirror", "component", 1900, "under_limit"),
        _item("Rotor at month nine", "component", 5400, "service_life", component="brake_rotor", age=9),
        _item("Timing belt at month eighteen", "component", 8400, "service_life", component="timing_belt", age=18),
        _item("Brake labor at month nine", "labor", 8400, "service_life_label", component="brake_labor", age=9),
        _item("Oil and filter service", "maintenance", 1600, "exclusion"),
        _item("Unpaid control arm", "component", 2700, "unpaid_record", record="estimate"),
        _item("Rental car, two days", "rental", 1100, "under_limit"),
        _item("Serpentine belt", "component", 2300, "under_limit"),
    ),
}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
