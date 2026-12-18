"""Plan forward-only historical calibration folds from caller-supplied metadata."""

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from itertools import pairwise

import pandas as pd


BASE_START = date(2001, 1, 1)
PROTECTED_START = date(2024, 1, 1)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Adjacent scoring edges define half-open folds. The last edge starts protection."""

    base_start: date = BASE_START
    calibration_start: date = date(2022, 1, 1)
    scoring_edges: tuple[date, ...] = (
        date(2022, 7, 1), date(2023, 1, 1), date(2023, 7, 1), PROTECTED_START,
    )
    min_calibration_fights: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.scoring_edges, tuple) or len(self.scoring_edges) < 2:
            raise ValueError("scoring_edges must be a tuple of at least two dates")
        bounds = (self.base_start, self.calibration_start, *self.scoring_edges)
        if any(type(day) is not date for day in bounds):
            raise ValueError("all boundaries must be calendar dates")
        if any(left >= right for left, right in pairwise(bounds)):
            raise ValueError("base, calibration and scoring boundaries must strictly increase")
        if self.base_start < BASE_START:
            raise ValueError(f"base training cannot start before {BASE_START}")
        if bounds[-1] > PROTECTED_START:
            raise ValueError(f"scoring must end by {PROTECTED_START} (exclusive)")
        if type(self.min_calibration_fights) is not int or self.min_calibration_fights < 1:
            raise ValueError("min_calibration_fights must be a positive integer")


@dataclass(frozen=True, slots=True)
class Fight:
    fight_id: str
    event: str
    event_date: date


@dataclass(frozen=True, slots=True)
class Population:
    """One entry per fight, ordered by calendar date then fight ID."""

    fights: tuple[Fight, ...]

    @property
    def fight_ids(self) -> tuple[str, ...]:
        return tuple(f.fight_id for f in self.fights)

    @property
    def fight_count(self) -> int:
        return len(self.fights)

    @property
    def event_count(self) -> int:
        return len({f.event for f in self.fights})

    @property
    def min_date(self) -> date | None:
        return min((f.event_date for f in self.fights), default=None)

    @property
    def max_date(self) -> date | None:
        return max((f.event_date for f in self.fights), default=None)

    @property
    def digest(self) -> str:
        return sha256("\n".join(sorted(self.fight_ids)).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CalibrationFold:
    calibration: Population
    scoring: Population

    def __post_init__(self) -> None:
        latest_fit = self.calibration.max_date
        earliest_score = self.scoring.min_date
        if latest_fit is None or earliest_score is None:
            raise ValueError("calibration and scoring populations must be nonempty")
        if latest_fit >= earliest_score:
            raise ValueError("calibration must strictly precede scoring")


@dataclass(frozen=True, slots=True)
class BenchmarkPlan:
    config: BenchmarkConfig
    base: Population
    folds: tuple[CalibrationFold, ...]
    pooled: Population
    before_base: Population
    protected: Population
    non_binary: Population


def _identifier(value: object, column: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"{column} must be a nonempty, trimmed, printable string")
    return value


def _calendar_date(value: object, fight_id: str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, datetime) and not pd.isna(value):
        if value.tzinfo is None and value == datetime(value.year, value.month, value.day):
            return value.date()
    if isinstance(value, str):
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if day.isoformat() == value:
                return day
    raise ValueError(f"invalid event_date for {fight_id}: expected YYYY-MM-DD or a naive calendar date")


def _validated_rows(rows: pd.DataFrame) -> tuple[list[Fight], Population]:
    columns = ["fight_id", "event", "event_date", "is_binary"]
    if not isinstance(rows, pd.DataFrame):
        raise ValueError("expected a DataFrame of historical fights")
    for column in columns:
        if list(rows.columns).count(column) != 1:
            raise ValueError(f"expected exactly one {column} column")

    seen = set()
    event_dates = {}
    binary, excluded = [], []
    for raw_id, raw_event, raw_date, eligible in rows[columns].itertuples(index=False, name=None):
        fight_id = _identifier(raw_id, "fight_id")
        event = _identifier(raw_event, "event")
        day = _calendar_date(raw_date, fight_id)
        if fight_id in seen:
            raise ValueError(f"duplicate fight_id: {fight_id}")
        seen.add(fight_id)
        if event_dates.setdefault(event, day) != day:
            raise ValueError(f"conflicting dates for event {event}")
        if not pd.api.types.is_bool(eligible):
            raise ValueError(f"is_binary must be boolean for {fight_id}")
        target = binary if eligible else excluded
        target.append(Fight(fight_id, event, day))

    for group in (binary, excluded):
        group.sort(key=lambda f: (f.event_date, f.fight_id))
    return binary, Population(tuple(excluded))


def plan_benchmark(rows: pd.DataFrame, config: BenchmarkConfig = BenchmarkConfig()) -> BenchmarkPlan:
    """Validate all rows and plan expanding folds without using winner direction.

    Supply fight_id, event, event_date and a boolean is_binary. Other columns
    and the index are ignored. Exclusions classify non-binary outcomes first.
    """
    if not isinstance(config, BenchmarkConfig):
        raise ValueError("config must be a BenchmarkConfig")
    binary, non_binary = _validated_rows(rows)

    def window(start: date, stop: date) -> Population:
        return Population(tuple(f for f in binary if start <= f.event_date < stop))

    base = window(config.base_start, config.calibration_start)
    last_training_date = base.max_date
    if last_training_date is None:
        raise ValueError("empty base training population")

    # One date per event and one row per ID make strict date separation
    # sufficient for both event and fight isolation within each fold.
    folds = []
    for start, stop in pairwise(config.scoring_edges):
        calibration = window(config.calibration_start, start)
        scoring = window(start, stop)
        first_calibration_date = calibration.min_date
        if first_calibration_date is None or calibration.fight_count < config.min_calibration_fights:
            raise ValueError(
                f"insufficient calibration history before {start}: "
                f"need {config.min_calibration_fights} fights, got {calibration.fight_count}"
            )
        if last_training_date >= first_calibration_date:
            raise ValueError("base training must strictly precede calibration")
        if not scoring.fights:
            raise ValueError(f"empty scoring population in [{start}, {stop})")
        folds.append(CalibrationFold(calibration, scoring))

    end = config.scoring_edges[-1]
    pooled = window(config.scoring_edges[0], end)
    if tuple(f for fold in folds for f in fold.scoring.fights) != pooled.fights:
        raise ValueError("scored folds do not exactly reconcile with the pooled window")

    return BenchmarkPlan(
        config=config,
        base=base,
        folds=tuple(folds),
        pooled=pooled,
        before_base=Population(tuple(f for f in binary if f.event_date < config.base_start)),
        protected=Population(tuple(f for f in binary if f.event_date >= end)),
        non_binary=non_binary,
    )
