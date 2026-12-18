"""Case and prediction records for the benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Line:
    index: int
    description: str
    category: str
    gross_cents: int
    record: str = "paid"
    component: str | None = None
    age_months: int | None = None


@dataclass(frozen=True)
class Case:
    """One synthetic claim. Labels on each line are the gold labels."""

    case_id: str
    lines: tuple[Line, ...]
    limit_cents: int
    in_period: bool = True
    notice_days: int = 10
    photo_included: bool = True
    limit_conflict: bool = False
    missing_file: bool = False
    policy_id: str = "MC-1"

    def __post_init__(self) -> None:
        if self.limit_cents <= 0:
            raise ValueError("limit_cents must be positive")
        if self.notice_days < 0:
            raise ValueError("notice_days must be >= 0")
        indexes = [line.index for line in self.lines]
        if indexes != list(range(len(self.lines))):
            raise ValueError("line indexes must be 0..n-1 in order")
        for line in self.lines:
            if line.gross_cents < 0:
                raise ValueError("gross_cents must be >= 0")
            if line.record not in {"paid", "estimate", "none"}:
                raise ValueError(f"unknown record {line.record}")


@dataclass(frozen=True)
class LineDecision:
    index: int
    category: str
    component: str | None
    status: str
    gross_cents: int
    covered_cents: int
    excluded_cents: int
    held_cents: int


@dataclass(frozen=True)
class Prediction:
    case_id: str
    completes: bool
    route: str
    disposition: str
    limit_cents: int
    claimed_cents: int | None
    covered_cents: int | None
    excluded_cents: int | None
    held_cents: int | None
    approved_cents: int | None
    lines: tuple[LineDecision, ...]
    hard_reasons: tuple[str, ...] = ()
    error: str | None = None
    readable: bool = True

    def as_dict(self) -> dict:
        return asdict(self)
