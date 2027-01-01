"""Matched-window, snow-depth and end-member checks for Section S11.11. Python 3.10+, NumPy and pandas.

python -B verify_paired.py --weather WEATHER_FOLDER --members END_MEMBERS.csv --out check
For the same-window analysis append --pred PATH/TO/Ablation_predictions.zip
(the prediction archive contains station observations and is not redistributed).
These checks do not fit models or infer the actual origin of chloride.
"""
import argparse
from pathlib import Path
import io
import json
import zipfile
import numpy as np
import pandas as pd

FOLDS = [f"y{year}" for year in range(2017, 2021)]
SEEDS = [42, 43, 45, 46, 47, 48, 49, 50, 51]
REPS = 2000


def save(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g", encoding="utf-8-sig")


def blocks(fold_index, block_h, n_hours):
    """Same year-specific draws as work/day3/blocks.py, shared by all stations."""
    k = (n_hours + block_h - 1) // block_h
    random = np.random.default_rng(7737 + block_h + 701 * fold_index)
    return np.vstack([np.ones(k), random.multinomial(k, np.ones(k) / k, size=REPS)])


def matched_windows(z, out):
    """Rebuild predictions on a common within-station support for two endpoints."""
    protocol = json.loads(z.read("Protocol.json"))
    assert protocol["seeds"] == SEEDS and protocol["years"] == FOLDS
    sites = protocol["sites"]
    assert len(sites) == len(set(sites)) == 8
    study_start = pd.Timestamp("2015-03-31 10:00")
    pooled = {b: np.zeros((REPS + 1, 11)) for b in (168, 336)}
    macro = {b: np.zeros((REPS + 1, 4)) for b in (168, 336)}
    for j, fold in enumerate(FOLDS, start=1):
        year = int(fold[1:])
        first = pd.Timestamp(year, 4, 1)
        start = (first - study_start) // pd.Timedelta("1h")
        n = (pd.Timestamp(year+1, 4, 1) - first) // pd.Timedelta("1h")
        draws = {b: blocks(j, b, n) for b in pooled}
        for site in sites:
            with np.load(io.BytesIO(z.read(f"{fold}/test/{site}.npz")), allow_pickle=False) as t:
                starts = t["starts"] - start
                assert starts.min() >= 0 and starts.max() <= n-12 and np.all(np.diff(starts) > 0)
                assert np.isfinite(t["last_chloride"]).all() and np.isfinite(t["actual"]).all()
                keep = t["last_chloride"] <= 640
                y = t["actual"]
                assert y.shape == (len(starts), 12)
                event = (y > 640).any(axis=1)
                # Paired responses are computed for each fitted seed first.
                # Binary counts and absolute errors are then averaged across seeds.
                obs = np.empty((len(y), 11))
                obs[:, :3] = np.column_stack([keep, keep & event, np.ones(len(y))])
                for i, model in enumerate(["full", "local_Cl_only"]):
                    x = np.stack([t[f"{model}_{seed}"] for seed in SEEDS])
                    assert np.isfinite(x).all()
                    ae = np.abs(x[:, :, -1] - y[:, -1]).mean(axis=0)
                    alert = (x > 640).any(axis=2).mean(axis=0)
                    obs[:, 3+i] = keep * ae
                    obs[:, 5+i] = keep * event * alert
                    obs[:, 7+i] = keep * alert
                    obs[:, 9+i] = ae
            for b, w in draws.items():
                sums = np.zeros((w.shape[1], obs.shape[1]))
                np.add.at(sums, starts // b, obs)
                totals = w @ sums
                assert totals[:, 0].min() > 0
                macro[b][:, :2] += totals[:, 3:5] / totals[:, :1] / 32
                macro[b][:, 2:] += totals[:, 9:] / totals[:, 2:3] / 32
                pooled[b] += totals
    rows = []
    for b, p in pooled.items():
        assert np.all(p[:, 1] > 0) and np.all(p[:, 7:9] > 0)
        outputs = [
            ("MAE_12h_station_year_equal", "mg/L", macro[b][:, :2]),
            ("MAE_12h_window_equal", "mg/L", p[:, 3:5] / p[:, :1]),
            ("POD_within12h", "%", 100 * p[:, 5:7] / p[:, 1:2]),
            ("FAR_within12h", "%", 100 * (1 - p[:, 5:7] / p[:, 7:9])),
            ("CSI_within12h", "fraction", p[:, 5:7] / (p[:, 1:2] + p[:, 7:9] - p[:, 5:7])),
            ("QC_all_origins_MAE_12h_station_year_equal", "mg/L", macro[b][:, 2:]),
        ]
        for name, unit, values in outputs:
            delta = values[:, 1] - values[:, 0]
            lower, upper = np.quantile(delta[1:], [.025, .975])
            qc = name.startswith("QC")
            rows.append(dict(block_days=b//24, replications=REPS, metric=name,
                             unit=unit, change_unit="percentage_points" if unit=="%" else unit,
                             n_origins=int(p[0,2] if qc else p[0,0]), n_crossing_windows=None if qc else int(p[0,1]),
                             full=values[0, 0], local_only=values[0, 1],
                             local_minus_full=delta[0], change_lo95=lower, change_hi95=upper))
    result = pd.DataFrame(rows)
    save(result, out / "Matched_windows.csv")
    print(result.query("block_days==7").to_string(index=False))


def snow(weather, out):
    """Rebuild all three daily cutoffs from the paired dates, including short year-end blocks."""
    f = pd.read_csv(weather/"Snow_pairs_daily.csv").query('pair=="P10"')
    assert set(f.selection) == {"same_cell"} and set(f.code.astype(str)) == {"6152695"}
    f = f.assign(date=pd.to_datetime(f.date))
    ref = pd.read_csv(weather/"Snow_depth.csv").query(
        'pair=="P10" and period=="all" and scheme=="zero_snow_both" and offset_days==0 '
        'and loss_threshold_cm==1 and melt_threshold_mm==1'
    ).set_index("end_utc_next_day")
    calendar = pd.date_range("2017-04-01", "2021-03-31")
    wy = calendar.year - (calendar.month < 4).astype(int)
    random = np.random.default_rng(20261229)
    rows = []
    for days in [7, 14]:
        indexes, weights = [], []
        for year in np.unique(wy):
            first = np.flatnonzero(wy == year)[::days]
            indexes.extend(first)
            k = len(first)
            weights.append(random.multinomial(k, np.full(k, 1/k), size=REPS))
        w = np.hstack(weights)
        for end, group in f.groupby("end_utc_next_day"):
            g = group.set_index("date").reindex(calendar)
            assert len(group) == g.loss_cm.notna().sum() > 0
            yes, no = g.loss_cm >= 1, g.loss_cm < 1
            hit = g.melt_mm >= 1
            parts = np.column_stack([yes & hit, yes, no & hit, no]).astype(float)
            a, b, c, d = parts.sum(axis=0)
            draws = w @ np.add.reduceat(parts, indexes, axis=0)
            valid = (draws[:, 1] > 0) & (draws[:, 3] > 0)
            assert valid.sum() >= .95 * REPS
            m = draws[valid]
            ci = np.quantile(m[:, 0] / m[:, 1] - m[:, 2] / m[:, 3], [.025, .975])
            diff = a/b - c/d
            np.testing.assert_allclose([diff, *ci],
                ref.loc[end, ["rate_difference", f"rate_difference_B{days}_lo",
                              f"rate_difference_B{days}_hi"]].to_numpy(float), atol=1e-9)
            rows.append(dict(gauge="Georgetown", site="Silver", utc_end_next_day=end, block_days=days,
                             draws_valid=valid.sum(), depth_loss_hit=a, depth_loss_n=b,
                             no_loss_hit=c, no_loss_n=d, rate_loss_pct=100*a/b,
                             rate_no_loss_pct=100*c/d, diff_pp=diff*100,
                             diff_lo95_pp=ci[0]*100, diff_hi95_pp=ci[1]*100))
    result = pd.DataFrame(rows)
    save(result, out / "Silver_snow_contrast.csv")
    print(result.query("block_days==7").to_string(index=False))


def allocation(members, out):
    """Compare allocations under equal measured total transport."""
    x = pd.read_csv(members).query("BFImax==0.65").copy()
    assert len(x) == 120 and x.max_mass_residual_kg_h.max() < 1.e-8
    assert x.groupby(["fold", "station"]).n_obs.nunique().max() == 1
    np.testing.assert_allclose(x.mean_base_eq_kg_day + x.mean_quick_eq_kg_day,
                               x.mean_total_eq_kg_day, atol=1.e-6)
    q = x.pivot(index=["fold", "station"], columns="assumed_Cb_over_Cq", values="mean_total_eq_kg_day")
    for r in [.5, 2.]:
        np.testing.assert_allclose(q[r], q[1.], atol=1.e-6)
    p = x.pivot(index=["fold", "station"], columns="assumed_Cb_over_Cq", values="fraction")
    assert (p[.5] <= p[1.]).all() and (p[1.] <= p[2.]).all()
    summary = (p * 100).rename(columns={.5:"pct_ratio_0_5", 1.:"pct_ratio_1", 2.:"pct_ratio_2"})
    summary["constant_mean_total_kg_day"] = q[1.]
    summary["spans_half"] = (p[.5] < .5) & (p[2.] > .5)
    summary = summary.reset_index()
    save(summary, out / "End_member_contrast.csv")
    print(summary.groupby("fold").spans_half.agg(["sum","count"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", type=Path)
    parser.add_argument("--members", type=Path)
    parser.add_argument("--pred", type=Path, help="Study ablation prediction archive")
    parser.add_argument("--out", type=Path, default=Path("paired_results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not any((args.weather, args.members, args.pred)):
        parser.error("Supply at least one of --weather, --members or --pred")
    if args.weather:
        snow(args.weather, args.out)
    if args.members:
        allocation(args.members, args.out)
    if args.pred:
        with zipfile.ZipFile(args.pred) as z:
            matched_windows(z, args.out)


if __name__ == "__main__":
    main()

