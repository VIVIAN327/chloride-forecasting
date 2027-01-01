"""Recompute the validation and test station rankings and the validation-only architecture order.

Used by report.py. The local predictions archive is never included in the output.
No training, test-score-based selection or pooling of predictions across seeds.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd


seeds = [42, 43, 45, 46, 47, 48, 49, 50, 51]
methods = ["CNN_GRU", "iDiffTransformer", "WaterQualityDL", "XGBoost"]
years = ["y2017", "y2018", "y2019", "y2020"]


def station_data(z, cfg, fold, split):
    site_files = {}
    hours = None
    plan = cfg["design"][fold]
    lower = plan["validation_start"] if split == "validation" else plan["test_start"]
    upper = plan["test_start"] if split == "validation" else plan["test_stop_exclusive"]
    for site in cfg["stations"]:
        archive = z.read(f"{fold}/{split}/{site}.npz")
        with np.load(io.BytesIO(archive), allow_pickle=False) as a:
            ti = a["issue_time"]
            assert (np.diff(ti) > np.timedelta64(0, "h")).all()
            assert ti[0] >= np.datetime64(lower)
            assert ti[-1] + np.timedelta64(12, "h") <= np.datetime64(upper)
            hours = ti if hours is None else np.intersect1d(hours, ti, assume_unique=True)
        site_files[site] = archive
    assert len(hours) == plan[split + "_common"]
    for site, archive in site_files.items():
        with np.load(io.BytesIO(archive), allow_pickle=False) as a:
            ti = a["issue_time"]
            cm = np.isin(ti, hours, assume_unique=True)
            assert np.array_equal(cm, a["common"])
            assert np.array_equal(ti[cm], hours)
            assert a["actual"].shape == (len(ti), 12)
            assert np.isfinite(a["actual"]).all()
            yield site, a, cm


def validation_only(z, cfg):
    scores = []
    for fold in ["fixed", *years]:
        maes = {method: [] for method in methods}
        for site, a, cm in station_data(z, cfg, fold, "validation"):
            target = a["actual"][cm]
            for method in methods:
                for seed in seeds:
                    pred = a[f"{method}_{seed}"][cm]
                    assert pred.shape == target.shape
                    maes[method].append(np.abs(pred - target).mean())
        for method in methods:
            assert len(maes[method]) == 8 * 9
            scores.append((fold, method, np.mean(maes[method])))
    v = pd.DataFrame(scores, columns=["fold", "model", "validation_MAE"])
    v["rank"] = v.groupby("fold").validation_MAE.rank().astype(int)
    return v.sort_values(["fold", "rank"]).reset_index(drop=True)


def test_scores(z, cfg):
    by_seed = []
    silver = []
    for fold in years:
        for site, a, cm in station_data(z, cfg, fold, "test"):
            y = a["actual"][:, 11]
            baseline = a["last_chloride"]
            np.testing.assert_array_equal(baseline, a["Persistence_0"][:, 11])
            for method in methods:
                pred = np.stack([a[f"{method}_{s}"][:, 11] for s in seeds])
                for cohort, mask in (("common", cm), ("station", np.ones(len(cm), dtype=bool))):
                    obs = y[mask]
                    forecast = pred[:, mask]
                    residual = forecast - obs
                    denom = ((obs - obs.mean()) ** 2).sum()
                    baseline_mae = np.abs(baseline[mask] - obs).mean()
                    assert denom > 0 and baseline_mae > 0 and np.isfinite(residual).all()
                    nse = 1 - (residual ** 2).sum(axis=1) / denom
                    mae = np.abs(residual).mean(axis=1)
                    skill = 1 - mae / baseline_mae
                    for j, seed in enumerate(seeds):
                        by_seed.append([fold, cohort, site, method, seed, len(obs),
                                        nse[j], mae[j], skill[j]])
                    if site == "Silver" and method == "CNN_GRU":
                        silver.append(dict(fold=fold, cohort=cohort, hours=len(obs),
                                           exceedance_hours=int((obs > 640).sum()),
                                           hits_by_seed=((forecast > 640) & (obs > 640)).sum(axis=1).tolist()))
    cols = ["fold", "cohort", "station", "model", "seed", "n", "NSE", "MAE", "MAE_skill"]
    raw = pd.DataFrame(by_seed, columns=cols)
    assert len(raw) == 4 * 2 * 8 * 4 * 9
    keys = cols[1:4]
    metrics = cols[5:]
    annual = raw.groupby(["fold", *keys], as_index=False)[metrics].mean()
    avg = annual.groupby(keys, as_index=False)[metrics].mean()
    for metric in ["NSE", "MAE_skill"]:
        avg[metric + "_rank"] = avg.groupby(["cohort", "model"])[metric].rank(ascending=False).astype(int)
    return annual, avg, silver


