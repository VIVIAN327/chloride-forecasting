"""48-hour as-of predictors, 12 untouched targets, and shared station cohorts.

Time is a single monotonically increasing hourly axis. Supply UTC for civil time
data after resolving folds/gaps. For the archived clock, pass explicitly naive
start labels with label_to_end_h=1. Availability of a feature must be established
before it enters this matrix. Do not interpolate across future times.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd

HISTORY, HORIZON = 48, 12
HOUR = np.timedelta64(1, "h")


def _ensure(condition, message):
    if not condition:
        raise ValueError(message)


def _clock(t):
    times = pd.DatetimeIndex(t)
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    a = times.to_numpy(dtype="datetime64[ns]")
    _ensure(len(a) > 0 and not np.isnat(a).any(), "Clock contains NaT or is empty")
    _ensure((np.diff(a) > np.timedelta64(0, "ns")).all(), "Duplicate or reversed timestamps")
    return a


def _boundary(t, value):
    v = pd.Timestamp(value)
    if v.tz is not None:
        v = v.tz_convert("UTC").tz_localize(None)
    _ensure(not pd.isna(v), "Undefined partition boundary")
    return int(np.searchsorted(t, v.to_datetime64()))


def _span_ok(t, valid, start, stop):
    # start inclusive, stop exclusive. Prefix sums count rejected rows and
    # discontinuities internal to each span, ignoring edges outside the span.
    defects = np.r_[0, np.cumsum(~valid)]
    events = np.r_[0, np.cumsum(np.r_[False, np.diff(t) != HOUR])]
    return ((defects[stop] == defects[start]) &
            (events[stop] == events[start + 1]))


def eligible(t, valid, y, lo, hi):
    """First target index s, history [s-48,s), labels [s,s+12)."""
    s = np.arange(max(lo, HISTORY), hi-HORIZON+1, dtype=np.int64)
    clock_ok = _span_ok(t, valid, s-HISTORY, s+HORIZON)
    bad = np.r_[0, np.cumsum(~(np.isfinite(y) & (y > 0)))]
    labels_ok = bad[s+HORIZON] == bad[s-1]
    return s[labels_ok & clock_ok], {
        "candidates": len(s), "invalid_time_or_row": int((~clock_ok).sum()),
        "invalid_current_or_label": int((~labels_ok).sum()),
        "excluded_by_both": int((~labels_ok & ~clock_ok).sum()),
        "kept": int((labels_ok & clock_ok).sum())}


def pretraining_starts(t, valid, n_train):
    """Separate 80/20 sub-blocks within outer train. No overlapping windows."""
    split = (4 * n_train) // 5
    def starts(a, b):
        s = np.arange(a+HISTORY, b+1, 6, dtype=np.int64)
        return s[_span_ok(t, valid, s-HISTORY, s)]
    return starts(0, split), starts(split, n_train)


@dataclass(frozen=True)
class Transforms:
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    logged: np.ndarray
    ml_median: np.ndarray
    scale: np.ndarray
    offset: np.ndarray

    @classmethod
    def from_training(cls, train):
        _ensure(np.isfinite(train).any(axis=0).all(), "Feature entirely absent in training")
        std = np.nanstd(train, axis=0)
        logged = (np.nanmin(train, axis=0) >= 0) & (pd.DataFrame(train).skew().to_numpy() > 1)
        z = train.copy()
        z[:, logged] = np.log1p(z[:, logged])
        low, high = np.nanmin(z, axis=0), np.nanmax(z, axis=0)
        span = high-low
        scale = 1 / np.where(span < 10*np.finfo(z.dtype).eps, 1., span)
        return cls(np.nanmedian(train, axis=0), np.nanmean(train, axis=0),
                   np.where(std == 0, 1., std), logged, np.nanmedian(z, axis=0),
                   scale, -low*scale)

    def encode(self, x):
        std = (np.where(np.isfinite(x), x, self.median) - self.mean)/self.std
        z = x.copy()
        _ensure(not np.any(z[:, self.logged] <= -1), "Value outside log1p domain")
        z[:, self.logged] = np.log1p(z[:, self.logged])
        cnn = np.where(np.isfinite(z), z, self.ml_median) * self.scale + self.offset
        _ensure(np.isfinite(cnn).all() and np.isfinite(std).all(), "Non-finite predictors")
        return std.astype("float32"), cnn.astype("float32")

    def decode(self, pred, j, *, last_scaled=None):
        p = np.asarray(pred, dtype=np.float64)
        if last_scaled is None:
            return p * self.std[j]+self.mean[j]
        z = (p + last_scaled - self.offset[j])/self.scale[j]
        return np.expm1(z) if self.logged[j] else z


class Timeline:
    """Source-interval labels set split boundaries. Expose no test rows by default."""
    def __init__(self, frame, targets, *, validation_start, test_start,
                 label_to_end_h, valid_rows=None, with_test=False,
                 expected_training_hash=None):
        _ensure(frame.columns.is_unique, "Duplicate channel names")
        _ensure(label_to_end_h in (0, 1), "Choose 0 for end labels or 1 for start labels")
        labels = _clock(frame.index)
        ntr = _boundary(labels, validation_start)
        nval = _boundary(labels, test_start)
        _ensure(ntr >= HISTORY + HORIZON and nval-ntr >= HORIZON, "Training/validation too short")
        stop = len(labels) if with_test else nval
        _ensure(not with_test or stop-nval >= HORIZON, "Test too short")
        self.columns = list(frame.columns)
        self.targets = {s: self.columns.index(c) for s, c in targets.items()}
        _ensure(len(self.targets)>0 and len(set(self.targets.values()))==len(self.targets),
                "Need distinct target columns")
        self.t = labels[:stop] + HOUR * label_to_end_h
        self.valid = np.ones(stop, dtype=bool)
        if valid_rows is not None:
            if isinstance(valid_rows, pd.Series):
                _ensure(valid_rows.index.equals(frame.index), "Row-mask timestamps differ")
            valid = np.asarray(valid_rows)
            _ensure(valid.dtype == bool and valid.shape == (len(frame),), "Use a complete Boolean row mask")
            self.valid &= valid[:stop]
        x = np.array(frame.iloc[:stop].to_numpy(dtype=np.float64, na_value=np.nan),
                     dtype=np.float64, order='C', copy=True)
        x[~np.isfinite(x)] = np.nan
        x[~self.valid, :] = np.nan
        for col in self.targets.values():
            x[x[:, col] <= 0, col] = np.nan
        self.raw, self.obs = x, np.isfinite(x)
        h = hashlib.sha256()
        h.update(repr((self.columns, self.targets, ntr, nval)).encode())
        for a in (self.t, self.valid, self.raw):
            h.update(np.ascontiguousarray(a[:nval]).tobytes())
        self.training_hash = h.hexdigest()
        if with_test:
            _ensure(self.training_hash == expected_training_hash, "Training/validation prefix has changed")
        self.transforms = Transforms.from_training(x[:ntr])
        self.standard, self.cnn = self.transforms.encode(x)
        self.bounds = {"train": (0, ntr), "validation": (ntr, nval)}
        if with_test:
            self.bounds["test"] = (nval, stop)
        self.pretrain = pretraining_starts(self.t, self.valid, ntr)
        self.starts, self.audit = {}, {}
        for station, j in self.targets.items():
            self.starts[station], self.audit[station] = {}, {}
            for part, (a, b) in self.bounds.items():
                s, stats = eligible(self.t, self.valid, self.raw[:,j], a, b)
                self.starts[station][part] = s
                self.audit[station][part] = stats

    def common_starts(self, part):
        cohorts = [self.starts[s][part] for s in self.targets]
        return np.asarray(sorted(set.intersection(*map(set, cohorts))), dtype=np.int64)

    def batch(self, station, part, ids):
        """ids index station-specific eligible starts, not rows in the source."""
        j = self.targets[station]
        s = np.atleast_1d(self.starts[station][part][ids])
        past = s[:,None] + np.arange(-HISTORY, 0)
        future = s[:,None] + np.arange(HORIZON)
        actual = self.raw[future, j]
        last = self.cnn[s-1, j, None]
        z = np.log1p(actual) if self.transforms.logged[j] else actual
        native = z * self.transforms.scale[j] + self.transforms.offset[j]
        return {
            "starts": s, "issue_time": self.t[s-1], "target_times": self.t[future],
            "actual": actual, "persistence": self.raw[s-1, j, None],
            "history": self.standard[past], "history_observed": self.obs[past],
            "standardized_y": ((actual-self.transforms.mean[j])/self.transforms.std[j]).astype('float32'),
            "cnn_inputs": {"sequence": self.cnn[past], "last_scaled": last,
                           "future_weather": np.zeros((len(s), HORIZON, 24), dtype=np.float32)},
            "cnn_y": (native-last).astype('float32')}
