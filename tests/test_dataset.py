import json

from claim_boundary.cases import benchmark_cases, dev_cases
from claim_boundary.dataset import case_from_record, dataset_rows, public_input, write_dataset
from claim_boundary.gold import adjudicate, remaining_cents


def _find(sector: str, mechanism: str, description: str):
    return next(
        row
        for row in dataset_rows()
        if row["sector"] == sector
        and row["mechanism"] == mechanism
        and row["split"] == "test"
        and row["input"]["lines"][0]["description"] == description
    )


def test_five_hundred_repair_claims():
    rows = dataset_rows()
    assert len(rows) == 500
    expected = {"motorcycle": 167, "dwelling": 167, "car": 166}
    for sector, size in expected.items():
        chosen = [row for row in rows if row["sector"] == sector]
        assert len(chosen) == size
        assert sum(row["split"] == "dev" for row in chosen) == 12
    motorcycle_dev = [row["id"] for row in rows if row["split"] == "dev" and row["sector"] == "motorcycle"]
    assert motorcycle_dev == [case.case_id for case in benchmark_cases()]
    assert {case.case_id for case, _mechanism in dev_cases()} == {row["id"] for row in rows if row["split"] == "dev"}


def test_input_hides_gold_labels_and_matches_the_fold():
    ids = set()
    for row in dataset_rows():
        assert row["id"] not in ids
        ids.add(row["id"])
        dumped = json.dumps(row["input"])
        assert '"category"' not in dumped
        assert '"component"' not in dumped
        rebuilt = case_from_record(row)
        gold = adjudicate(rebuilt)
        assert gold.route == row["decide_gold"]["route"]
        assert gold.approved_cents == row["decide_gold"]["approved_cents"]
        assert [line.status for line in gold.lines] == [line["status"] for line in row["decide_gold"]["lines"]]
        assert row["input"] == public_input(rebuilt)
        if row["input"]["missing_file"]:
            assert row["classify_scored"] is False
            assert gold.approved_cents is None
        else:
            assert row["classify_scored"] is True
            assert gold.claimed_cents == gold.covered_cents + gold.excluded_cents + gold.held_cents


def test_notice_boundary_and_half_up_and_labor_label():
    rows = {row["id"]: row for row in dataset_rows()}
    half = rows["mc-half-up"]["decide_gold"]
    assert (half["covered_cents"], half["excluded_cents"]) == remaining_cents(100, 24, 10)

    on_time = _find("motorcycle", "notice_boundary", "New tire")
    late = _find("motorcycle", "late_notice", "New tire")
    assert on_time["input"]["notice_days"] == 45
    assert on_time["decide_gold"]["route"] == "auto_approve"
    assert late["input"]["notice_days"] == 46
    assert late["decide_gold"]["route"] == "human_review"

    dwelling_on_time = _find("dwelling", "notice_boundary", "New window sash")
    dwelling_late = _find("dwelling", "late_notice", "New window sash")
    assert dwelling_on_time["input"]["notice_days"] == 30
    assert dwelling_on_time["decide_gold"]["route"] == "auto_approve"
    assert dwelling_late["input"]["notice_days"] == 31
    assert dwelling_late["decide_gold"]["route"] == "human_review"

    labor = _find("motorcycle", "service_life_label", "Frame labor on the spar")
    spar = _find("motorcycle", "service_life", "Frame spar at month thirty")
    assert labor["decide_gold"]["approved_cents"] == 9000
    assert spar["decide_gold"]["approved_cents"] == 4500
    assert _find("motorcycle", "photo_does_not_hold", "Chain and sprocket")["decide_gold"]["route"] == "auto_approve"
    assert _find("motorcycle", "held_only", "Fairing paint")["decide_gold"]["route"] == "human_review"
    hold = next(
        row
        for row in dataset_rows()
        if row["sector"] == "motorcycle" and row["mechanism"] == "cross_document_hold" and row["split"] == "test"
    )
    assert hold["decide_gold"]["route"] == "partial_approve_with_hold"

    roof_labor = _find("dwelling", "service_life_label", "Roof labor on the membrane")
    membrane = _find("dwelling", "service_life", "Roof membrane at month sixty")
    assert roof_labor["decide_gold"]["approved_cents"] == 9000
    assert membrane["decide_gold"]["approved_cents"] == 4500

    car_half = rows["cr-half-up"]["decide_gold"]
    assert (car_half["covered_cents"], car_half["excluded_cents"]) == remaining_cents(100, 36, 10)
    car_on_time = _find("car", "notice_boundary", "New brake rotor")
    car_late = _find("car", "late_notice", "New brake rotor")
    assert car_on_time["input"]["notice_days"] == 21
    assert car_on_time["decide_gold"]["route"] == "auto_approve"
    assert car_late["input"]["notice_days"] == 22
    assert car_late["decide_gold"]["route"] == "human_review"
    brake_labor = _find("car", "service_life_label", "Brake labor on the rotor")
    rotor = _find("car", "service_life", "Rotor at month eighteen")
    assert brake_labor["decide_gold"]["approved_cents"] == 9000
    assert rotor["decide_gold"]["approved_cents"] == 4500
    assert _find("car", "photo_does_not_hold", "Radiator hose")["decide_gold"]["route"] == "auto_approve"
    assert _find("car", "held_only", "Body paint")["decide_gold"]["route"] == "human_review"


def test_write_roundtrip(tmp_path):
    manifest = write_dataset(tmp_path)
    assert manifest["total"] == 500
    assert manifest["counts"]["dev"]["rows"] == 36
    assert manifest["counts"]["test"]["rows"] == 464
    assert manifest["counts"]["dev"]["motorcycle"] == 12
    assert manifest["counts"]["test"]["dwelling"] == 155
    assert manifest["counts"]["dev"]["car"] == 12
    assert manifest["counts"]["test"]["car"] == 154
    written = (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(written) == manifest["counts"]["test"]["rows"]
    first = json.loads(written[0])
    assert first["split"] == "test"
    assert "decide_gold" in first and "classify_gold" in first
