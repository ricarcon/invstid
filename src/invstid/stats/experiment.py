"""Experiment design and reproducibility for time-ordered data.

Two problems spoil most backtests and indicator studies: evaluating on the
same data used to choose parameters, and not being able to say afterwards
exactly what was run. This module helps with both.

- :func:`holdout_split` and :func:`walk_forward_splits` produce
  chronological train/test positions with an optional gap (embargo) between
  them, so that overlapping forward windows cannot leak test information
  into training.
- :class:`ExperimentRecord` captures what is needed to rerun a study: name,
  seed, parameters, fingerprints of the input data, and library versions.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["ExperimentRecord", "fingerprint", "holdout_split", "walk_forward_splits"]


def _check_n(n) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer of at least 2")
    return int(n)


def _check_gap(gap) -> int:
    if isinstance(gap, bool) or not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a non-negative integer")
    return int(gap)


def holdout_split(n: int, test_fraction: float = 0.3, gap: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Chronological train and test positions for ``n`` observations.

    The last ``test_fraction`` of observations form the test set. ``gap``
    observations before it are left out of both sets; set it to at least the
    longest forward horizon used to build outcomes.
    """
    n, gap = _check_n(n), _check_gap(gap)
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    n_test = max(1, round(n * test_fraction))
    train_end = n - n_test - gap
    if train_end < 1:
        raise ValueError("no training observations remain; reduce test_fraction or gap")
    return np.arange(train_end), np.arange(n - n_test, n)


def walk_forward_splits(
    n: int,
    n_splits: int = 5,
    *,
    test_size: int | None = None,
    min_train_size: int | None = None,
    gap: int = 0,
    expanding: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Successive chronological train/test splits (walk-forward evaluation).

    The final ``n_splits * test_size`` observations are divided into
    consecutive test blocks (by default ``test_size = n // (n_splits + 1)``).
    Each test block is preceded by ``gap`` excluded observations and, before
    them, a training window: every earlier observation when ``expanding``,
    otherwise the most recent ``min_train_size`` observations.
    """
    n, gap = _check_n(n), _check_gap(gap)
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    size = test_size if test_size is not None else n // (n_splits + 1)
    if size < 1:
        raise ValueError("test_size must be positive")
    first_test = n - n_splits * size
    min_train = min_train_size if min_train_size is not None else first_test - gap
    if min_train < 1 or first_test - gap < min_train:
        raise ValueError("not enough observations for the requested splits")
    for k in range(n_splits):
        test_start = first_test + k * size
        train_end = test_start - gap
        train_start = 0 if expanding else train_end - min_train
        yield np.arange(train_start, train_end), np.arange(test_start, test_start + size)


def fingerprint(data) -> str:
    """SHA-256 of a DataFrame, Series, array or JSON-serializable value.

    Tabular data is hashed through a canonical CSV rendering (17 significant
    digits, index and column labels included), so the fingerprint depends on
    the values, not on memory layout or library internals.
    """
    if isinstance(data, (pd.DataFrame, pd.Series)):
        payload = data.to_csv(float_format="%.17g", lineterminator="\n").encode("utf-8")
    elif isinstance(data, np.ndarray):
        payload = (
            pd.DataFrame(np.atleast_2d(data) if data.ndim < 2 else data)
            .to_csv(float_format="%.17g", lineterminator="\n")
            .encode("utf-8")
        )
        payload += f"|shape={data.shape}".encode()
    else:
        payload = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _versions() -> dict[str, str]:
    import invstid

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "invstid": invstid.__version__,
    }


@dataclass
class ExperimentRecord:
    """What was run, on which data, with which software.

    Create one at the start of a study with :meth:`create`, add results with
    :meth:`add_result`, and :meth:`save` it next to the outputs. Records are
    plain JSON.
    """

    name: str
    seed: int | None
    parameters: dict = field(default_factory=dict)
    data: dict[str, str] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    created_utc: str = ""
    results: dict = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def create(
        cls,
        name: str,
        *,
        seed: int | None = None,
        parameters: Mapping | None = None,
        data: Mapping[str, object] | None = None,
        notes: str = "",
    ) -> ExperimentRecord:
        """Start a record. ``data`` maps names to inputs, which are fingerprinted."""
        if not isinstance(name, str) or not name:
            raise ValueError("name must be a non-empty string")
        return cls(
            name=name,
            seed=seed,
            parameters=json.loads(json.dumps(dict(parameters or {}), default=str)),
            data={key: fingerprint(value) for key, value in (data or {}).items()},
            versions=_versions(),
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            notes=notes,
        )

    def rng(self) -> np.random.Generator:
        """A NumPy generator seeded from this record."""
        return np.random.default_rng(self.seed)

    def add_result(self, key: str, value) -> None:
        """Store a JSON-serializable result (NumPy scalars are converted)."""
        self.results[key] = json.loads(json.dumps(value, default=_jsonable))

    def matches_data(self, name: str, data) -> bool:
        """Whether ``data`` has the fingerprint recorded under ``name``."""
        return self.data.get(name) == fingerprint(data)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ExperimentRecord:
        return cls(**json.loads(text))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ExperimentRecord:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return json.loads(value.to_json())
    return str(value)
