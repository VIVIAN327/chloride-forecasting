"""Paired sensitivity checks for the two CNN–GRU input sets. Python 3.10+, NumPy, pandas.

python score_robustness.py --pred Ablation_predictions.zip --out scores
python score_robustness.py --pred Ablation_predictions.zip --refits refits --expected-refits 54 --out revised

The original archive has Protocol.json and {fold}/test/{station}.npz. Refit
files use the same relative paths under --refits. Each must carry the three
unchanged arrays starts, last_chloride, actual and the forecasts to replace
(full_42, local_Cl_only_42, etc.). Forecast_sources.csv enumerates every
replacement and reuse. The predictions and observed series require access
to the monitoring data and are not included in the public code.

The station-omission check changes only the evaluation set. In the refit
check each forecast changes only if supplied. The common endpoint sample is
all eligible windows at that station starting at or below 640 mg/L. Errors
at lead 12 h and hits on any crossing within 12 h are computed by seed before
pooling. POD uses observed crossing windows, FAR uses predicted warnings.
Overlapping windows are not independent events. Calendar blocks start on
1 April and the last partial block is retained. Block counts are shared across
all sites, models and seeds within each test year. Intervals condition on
the fitted models and years and do not adjust for multiple comparisons.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [42, 43, 45, 46, 47, 48, 49, 50, 51]
SITES = ["MGCC", "Old Derry", "Levi", "Fletchers", "Belfountain", "Silver", "Cataract", "Hwy10"]
FOLDS = [f"y{year}" for year in range(2017, 2021)]
MODELS = ["full", "local_Cl_only"]
KEYS = {f"{model}_{seed}" for model in MODELS for seed in SEEDS}
FIXED = {"starts", "last_chloride", "actual"}
DAYS = [7, 14]
REPS = 2000
LABELS = ["original_full", "original_local", "updated_full", "updated_local"]
# Four contrasts: within each model pair, then updated minus original by input set.
PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def draw_weights(index, days, hours):
    k = (hours + days * 24 - 1) // (days * 24)
    rng = np.random.default_rng(7737 + days * 24 + 701 * (index + 1))
    return np.vstack([np.ones(k), rng.multinomial(k, np.ones(k) / k, size=REPS)])


def replacements(root, rel, original):
    if root is None or not (root / rel).exists():
        return {}
    with np.load(root / rel, allow_pickle=False) as new:
        fields = set(new.files)
        require(len(fields) == len(new.files) and FIXED < fields <= FIXED | KEYS,
                f"Invalid fields in {rel}: {fields - KEYS - FIXED}")
        for key in FIXED:
            np.testing.assert_array_equal(new[key], original[key], err_msg=f"{rel}: {key}")
        return {k: new[k] for k in fields - FIXED}


def cell_totals(archive, root, fold, site, first, hours, audit):
    rel = f"{fold}/test/{site}.npz"
    with np.load(io.BytesIO(archive.read(rel)), allow_pickle=False) as original:
        updates = replacements(root, rel, original)
        starts = original["starts"] - first
        last, y = original["last_chloride"], original["actual"]
        n = len(starts)
        require(starts.shape == (n,) and np.issubdtype(starts.dtype, np.integer)
                and n and 0 <= starts[0] <= starts[-1] <= hours-12
                and (np.diff(starts) > 0).all(), f"Unsorted or out-of-range origins: {rel}")
        require(last.shape == (n,) and y.shape == (n, 12)
                and np.isfinite(y).all() and np.isfinite(last).all()
                and y.min() > 0 and last.min() > 0, f"Invalid observations: {rel}")
        keep = last <= 640
        event = keep & (y > 640).any(axis=1)
        # [matched, events, all, 4 matched abs errors, 4 hits, 4 alerts, 4 all abs errors]
        obs = np.zeros((n, 19))
        obs[:, :3] = np.column_stack([keep, event, np.ones(n)])
        for im, model in enumerate(MODELS):
            base, changed = [], []
            for seed in SEEDS:
                key = f"{model}_{seed}"
                a = original[key]
                b = updates.get(key, a)
                require(a.shape == b.shape == y.shape and np.isfinite(a).all()
                        and np.isfinite(b).all(), f"Invalid forecasts: {rel} {key}")
                base.append(a)
                changed.append(b)
                audit.append(dict(fold=fold, station=site, model=model, seed=seed,
                                  source="refit" if key in updates else "original",
                                  n_origins=n, n_origins_predictions_changed=int((a != b).any(1).sum())))
            for k, x in [(im, np.stack(base)), (im+2, np.stack(changed))]:
                ae = np.abs(x[:, :, -1] - y[:, -1]).mean(axis=0)
                warning = (x > 640).any(axis=2).mean(axis=0)
                obs[:, 3+k] = keep * ae
                obs[:, 7+k] = event * warning
                obs[:, 11+k] = keep * warning
                obs[:, 15+k] = ae
    return starts, obs


def read_inputs(pred, root, summaries=None):
    if root is not None:
        files = {p.relative_to(root).as_posix() for p in root.rglob("*.npz")}
        expected = {f"{f}/test/{s}.npz" for f in FOLDS for s in SITES}
        require(files and files <= expected, f"Empty refit directory or unknown paths: {files-expected}")
    audit = []
    matrices = {d: np.zeros((4, 8, REPS+1, 19)) for d in DAYS}
    t0 = pd.Timestamp("2015-03-31 10:00")
    with zipfile.ZipFile(pred) as archive:
        spec = json.loads(archive.read("Protocol.json"))
        require(spec["seeds"] == SEEDS and spec["years"] == FOLDS
                and spec["sites"] == SITES and spec["model"] == "CNN_GRU", "Unexpected protocol")
        for j, fold in enumerate(FOLDS):
            year = int(fold[1:])
            first = pd.Timestamp(year, 4, 1)
            hours = (pd.Timestamp(year+1, 4, 1)-first) // pd.Timedelta("1h")
            offset = (first-t0) // pd.Timedelta("1h")
            weights = {d: draw_weights(j, d, hours) for d in DAYS}
            for i, site in enumerate(SITES):
                starts, obs = cell_totals(archive, root, fold, site, offset, hours, audit)
                for d, w in weights.items():
                    sums = np.zeros((w.shape[1], 19))
                    np.add.at(sums, starts // (d*24), obs)
                    if d == 7 and summaries is not None:
                        columns = ["windows", "positive", "origins"] + [
                            stat + "_" + lab for stat in ["abs_error", "hits", "alerts", "all_abs_error"]
                            for lab in LABELS]
                        for idx, vector in enumerate(sums):
                            summaries.append(dict(fold=fold, station=site, block=idx, **dict(zip(columns, vector))))
                    matrices[d][j, i] = w @ sums
    return matrices, pd.DataFrame(audit)


def contrast(values, a, b):
    delta = values[:, b] - values[:, a]
    valid = np.isfinite(delta[1:])
    lo, hi = np.quantile(delta[1:][valid], [.025, .975]) if valid.any() else (np.nan, np.nan)
    return dict(reference=LABELS[a], comparator=LABELS[b], reference_value=values[0, a],
                comparator_value=values[0, b], change=delta[0], lo95=lo, hi95=hi,
                valid_draws=int(valid.sum()))


def metrics(m, days, pairs, **group):
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = [("MAE_12h", "mg/L", m[:, 3:7] / m[:, :1]),
                  ("POD_within12h", "percentage_points", 100 * m[:, 7:11] / m[:, 1:2]),
                  ("FAR_within12h", "percentage_points", 100 * (1 - m[:, 7:11] / m[:, 11:15]))]
    for name, units, x in scores:
        for a, b in pairs:
            yield dict(**group, block_days=days, n_windows=int(m[0, 0]), n_crossing_windows=int(m[0, 1]),
                       metric=name, change_unit=units, **contrast(x, a, b))


def omission(matrices):
    rows = []
    for d, m in matrices.items():
        by_site = m.sum(0)
        all_sites = by_site.sum(0)
        require(0 < all_sites[0, 1] <= all_sites[0, 0] <= all_sites[0, 2], 'Invalid pooled support')
        for i, omit in enumerate(["none"] + SITES):
            p = all_sites if i == 0 else all_sites - by_site[i-1]
            rows.extend(metrics(p, d, PAIRS[:1], omitted=omit))
    out = pd.DataFrame(rows)
    return out


def updated_scores(matrices, audit):
    """For each group report all years and years carrying at least one replaced forecast."""
    window_rows, all_rows = [], []
    i = SITES.index("Fletchers")
    updates = audit[audit.source == "refit"]
    for days, matrix in matrices.items():
        for cohort, ids in [("all_sites", range(8)), ("Fletchers", [i])]:
            used = updates[updates.station.isin([SITES[k] for k in ids])]
            affected = [j for j, f in enumerate(FOLDS) if f in set(used.fold)]
            groups = {"all_years": list(range(4))}
            if affected:
                groups["refit_years"] = affected
            if cohort == "Fletchers":
                # Training samples first overlap the high hours for tests starting in 2019.
                groups["training_overlap"] = [2, 3]
            for period, years in groups.items():
                subset = matrix[years][:, ids].sum(axis=(0, 1))
                window_rows.extend(metrics(subset, days, PAIRS, cohort=cohort, period=period,
                                          years=" ".join(FOLDS[j] for j in years)))
            if cohort == "Fletchers":
                for j, fold in enumerate(FOLDS):
                    groups[fold] = [j]
                for period, years in groups.items():
                    data = matrix[years, i]
                    # As in the original extreme-value check, give each year equal weight.
                    scores = (data[:, :, 15:19] / data[:, :, 2:3]).mean(axis=0)
                    for a, b in PAIRS:
                        all_rows.append(dict(period=period, years=" ".join(FOLDS[j] for j in years),
                                             block_days=days, n_origins=int(data[:, 0, 2].sum()),
                                             metric="MAE_12h_equal_year", change_unit="mg/L",
                                             **contrast(scores, a, b)))
    return pd.DataFrame(window_rows), pd.DataFrame(all_rows)


def main():
    parser = argparse.ArgumentParser(description="Paired scoring of original and updated forecasts")
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refits", type=Path, help="Root containing {fold}/test/{station}.npz")
    parser.add_argument("--expected-refits", type=int, help="Validate replacement count")
    parser.add_argument("--study-design", action="store_true",
                        help="Require exactly the 54 Fletchers replacements in the study")
    args = parser.parse_args()
    summaries = []
    matrices, audit = read_inputs(args.pred, args.refits, summaries)
    updates = audit[audit.source == "refit"]
    if args.expected_refits is not None:
        require(len(updates) == args.expected_refits,
                f"Expected {args.expected_refits} replacements, found {len(updates)}")
    if args.study_design:
        mask = (audit.station == "Fletchers") & audit.fold.isin(FOLDS[1:])
        require(len(updates) == 54 and (mask == (audit.source == "refit")).all(),
                "Study requires both Fletchers input sets for y2018-y2020 and all nine seeds")
    results = {"Station_omission.csv": omission(matrices), "Forecast_sources.csv": audit}
    if args.refits is not None:
        results["Weekly_totals.csv"] = pd.DataFrame(summaries)
        results["Refit_windows.csv"], results["Fletchers_MAE.csv"] = updated_scores(matrices, audit)
    elif any((args.out / name).exists() for name in ("Refit_windows.csv", "Fletchers_MAE.csv")):
        raise ValueError("Select an output directory without stale refit tables")
    args.out.mkdir(exist_ok=True, parents=True)
    print(f"Refit forecasts: {len(updates)}. Original forecasts retained: {len(audit)-len(updates)}.")
    for name, table in results.items():
        print(f"{name}: {len(table)} rows")
        table.to_csv(args.out / name, index=False, float_format="%.16g", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
