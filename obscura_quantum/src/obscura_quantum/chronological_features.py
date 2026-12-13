"""Historical-only replay of the four configured RF V2 numeric features."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import groupby
import math
from typing import Iterable

import numpy as np
import pandas as pd

FEATURES = ("log_amount", "amount_deviation", "avg_amount_24h", "txn_count_1h")
DAY_SECONDS = 86_400
HOUR_SECONDS = 3_600


@dataclass
class CardHistory:
    n: int = 0
    amount_sum: float = 0.0
    amount_sq_sum: float = 0.0
    last_timestamp: pd.Timestamp | None = None
    recent_24h: deque[tuple[int, float]] = field(default_factory=deque)
    recent_1h: deque[int] = field(default_factory=deque)
    amount_24h_sum: float = 0.0


class HistoricalFeatureBuilder:
    """Compute selected features before commit, rejecting out-of-order rows.

    Rows at the same timestamp should be passed together to ``replay``. Their
    features all see state strictly before that timestamp; the group is then
    committed as a unit. Labels are intentionally never read.
    """

    def __init__(self) -> None:
        self.cards: dict[int, CardHistory] = {}
        self.last_timestamp: pd.Timestamp | None = None

    def _state(self, card: int) -> CardHistory:
        return self.cards.setdefault(int(card), CardHistory())

    def features(self, row: object) -> dict[str, float]:
        """Return selected numeric inputs using prior history only."""
        timestamp = pd.Timestamp(getattr(row, "trans_date_trans_time"))
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError(
                f"Out-of-order transaction {timestamp} after {self.last_timestamp}"
            )
        amount = float(getattr(row, "amt"))
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("amt must be a finite nonnegative number")
        card = int(getattr(row, "cc_num"))
        state = self._state(card)
        ts = int(timestamp.timestamp())
        while state.recent_24h and state.recent_24h[0][0] < ts - DAY_SECONDS:
            _, old_amount = state.recent_24h.popleft()
            state.amount_24h_sum -= old_amount
        while state.recent_1h and state.recent_1h[0] < ts - HOUR_SECONDS:
            state.recent_1h.popleft()

        if state.n < 3:
            deviation = 0.0
        else:
            mean = state.amount_sum / state.n
            variance = max(state.amount_sq_sum / state.n - mean * mean, 0.0)
            deviation = (amount - mean) / max(math.sqrt(variance), 1.0)
        return {
            "log_amount": math.log1p(amount),
            "amount_deviation": deviation,
            "avg_amount_24h": (
                state.amount_24h_sum / len(state.recent_24h)
                if state.recent_24h
                else 0.0
            ),
            "txn_count_1h": float(len(state.recent_1h)),
        }

    def commit(self, row: object) -> None:
        timestamp = pd.Timestamp(getattr(row, "trans_date_trans_time"))
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError(
                f"Out-of-order transaction {timestamp} after {self.last_timestamp}"
            )
        card = int(getattr(row, "cc_num"))
        amount = float(getattr(row, "amt"))
        state = self._state(card)
        ts = int(timestamp.timestamp())
        state.n += 1
        state.amount_sum += amount
        state.amount_sq_sum += amount * amount
        state.recent_24h.append((ts, amount))
        state.recent_1h.append(ts)
        state.amount_24h_sum += amount
        state.last_timestamp = timestamp
        if self.last_timestamp is None or timestamp > self.last_timestamp:
            self.last_timestamp = timestamp

    def replay(self, frame: pd.DataFrame) -> np.ndarray:
        """Generate all feature rows; equal timestamps share a pre-group state."""
        if not frame["trans_date_trans_time"].is_monotonic_increasing:
            raise ValueError("Replay rows must be chronologically sorted")
        output = np.empty((len(frame), len(FEATURES)), dtype=np.float64)
        position = 0
        # Group consecutive timestamp ties in the tuple iterator. Pandas
        # DataFrame.groupby creates a costly temporary frame for every unique
        # timestamp in this large dataset.
        row_iter = frame.itertuples(index=False)
        for _, grouped_rows in groupby(
            row_iter, key=lambda row: row.trans_date_trans_time
        ):
            rows = list(grouped_rows)
            for row in rows:
                output[position] = [self.features(row)[name] for name in FEATURES]
                position += 1
            for row in rows:
                self.commit(row)
        return output


def replay_periods(
    builder: HistoricalFeatureBuilder, periods: Iterable[pd.DataFrame]
) -> list[np.ndarray]:
    """Replay contiguous chronological periods without resetting card history."""
    results = []
    for period in periods:
        results.append(builder.replay(period))
    return results
