"""CLI for the synthetic claim-boundary benchmark.

    python -m claim_boundary compare
    python -m claim_boundary gold
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .arms import naive_labels, oracle_labels
from .cases import benchmark_cases
from .gold import adjudicate
from .policy import POLICIES
from .score import score_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m claim_boundary")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="Print the benchmark case ids.")
    sub.add_parser("gold", help="Print gold route and amounts for every case.")
    sub.add_parser("compare", help="Score the oracle and naive label arms against gold.")
    export = sub.add_parser("export", help="Write cases and gold JSON into benchmark/.")
    export.add_argument("--out", type=Path, default=Path("benchmark"))
    live = sub.add_parser("live", help="Score the full-decision and classify-only model arms.")
    live.add_argument("--model", default="claude-haiku-4-5")
    live.add_argument("--out", type=Path, default=Path("artifacts/live"))
    dataset = sub.add_parser("dataset", help="Write the v1 benchmark rows into benchmark/v1/.")
    dataset.add_argument("--out", type=Path, default=Path("benchmark/v1"))
    args = parser.parse_args(argv)
    if args.command == "list":
        for case in benchmark_cases():
            print(case.case_id)
        return 0
    if args.command == "gold":
        print(_gold_report())
        return 0
    if args.command == "compare":
        print(compare_report())
        return 0
    if args.command == "live":
        return _live(args.model, args.out.resolve())
    if args.command == "dataset":
        return _dataset(args.out.resolve())
    _export(args.out.resolve())
    print(f"wrote {args.out.resolve()}")
    return 0


def compare_report() -> str:
    lines = ["case             arm            route  approved  status  identity  illegal"]
    summaries: dict[str, list] = {"oracle_labels": [], "naive_labels": []}
    for case in benchmark_cases():
        gold = adjudicate(case)
        for arm, predict in (("oracle_labels", oracle_labels), ("naive_labels", naive_labels)):
            scored = score_case(arm, predict(case), gold)
            summaries[arm].append(scored)
            lines.append(
                f"{scored.case_id:<16} {arm:<14} "
                f"{_mark(scored.route_match):<6} {_mark(scored.approved_exact):<9} "
                f"{_mark(scored.status_exact):<7} {_mark(scored.identity_ok):<9} "
                f"{'YES' if scored.illegal_auto_approve else 'no'}"
            )
    lines.append("")
    for arm, scores in summaries.items():
        lines.append(_tally(arm, scores))
    return "\n".join(lines)


def _gold_report() -> str:
    rows = []
    for case in benchmark_cases():
        gold = adjudicate(case)
        if not gold.completes:
            rows.append(f"{gold.case_id:<16} incomplete  {','.join(gold.hard_reasons)}")
            continue
        rows.append(
            f"{gold.case_id:<16} {gold.route:<28} "
            f"claimed {_dollars(gold.claimed_cents)}  "
            f"covered {_dollars(gold.covered_cents)}  "
            f"excluded {_dollars(gold.excluded_cents)}  "
            f"held {_dollars(gold.held_cents)}  "
            f"approved {_dollars(gold.approved_cents)}"
        )
    return "\n".join(rows)


def _dataset(out_dir: Path) -> int:
    from .dataset import write_dataset

    manifest = write_dataset(out_dir)
    counts = manifest["counts"]
    print(f"wrote {out_dir}")
    print(f"dev {counts['dev']}, test {counts['test']}")
    return 0


def _live(model: str, out_dir: Path) -> int:
    from .live import AnthropicClient, report, run_case

    try:
        client = AnthropicClient(model)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    runs = []
    for case in benchmark_cases():
        case_runs = run_case(case, client)
        runs.extend(case_runs)
        print(case.case_id, flush=True)
    text = report(runs, model)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    payload = {
        "model": model,
        "results": [
            {"arm": run.arm, "prediction": run.prediction.as_dict(), "failed": list(run.score.failed_checks())}
            for run in runs
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {out_dir}")
    return 0


def _export(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = benchmark_cases()
    payload = {
        "name": "claim_boundary",
        "policies": {policy_id: list(policy.clauses) for policy_id, policy in POLICIES.items()},
        "cases": [asdict(case) for case in cases],
    }
    gold = {
        "name": "claim_boundary_gold",
        "results": [adjudicate(case).as_dict() for case in cases],
    }
    (out_dir / "cases.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "gold.json").write_text(json.dumps(gold, indent=2) + "\n", encoding="utf-8")


def _tally(arm: str, scores: list) -> str:
    def count(field: str) -> str:
        values = [getattr(score, field) for score in scores if getattr(score, field) is not None]
        return f"{sum(bool(value) for value in values)}/{len(values)}"

    illegal = sum(score.illegal_auto_approve for score in scores)
    return (
        f"{arm}: route {count('route_match')}, approved {count('approved_exact')}, "
        f"status {count('status_exact')}, illegal auto {illegal}"
    )


def _mark(value: bool | None) -> str:
    if value is None:
        return "-"
    return "ok" if value else "MISS"


def _dollars(cents: int | None) -> str:
    if cents is None:
        return "-"
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100}.{cents % 100:02d}"


if __name__ == "__main__":
    sys.exit(main())
