"""Reconstruct Table S11p from seed-averaged weekly sums, using NumPy and pandas.

    python -B work/s11/robustness/omission.py scores --out by_site

The optional output directory receives Station_and_year.csv and Pair_omission.csv.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PREFIX = ""
FITS = ["original", "updated"]
FIELDS = ["windows", "positive"] + [
    f"{measure}_{fit}_{variant}" for fit in FITS
    for measure in ("abs_error", "hits", "alerts") for variant in ("full", "local")
]
METRICS = ["MAE_12h", "POD_within12h", "FAR_within12h"]


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)[()]


def scores(totals, fit):
    """Contrasts are local only minus full. Counts are averaged over seeds."""
    values = dict(zip(FIELDS, np.moveaxis(totals, -1, 0)))
    n = values["windows"]
    pos = values["positive"]

    def pair(field):
        return [values[f"{field}_{fit}_{variant}"] for variant in ("full", "local")]

    err, loc_err = pair("abs_error")
    tp, loc_tp = pair("hits")
    alerts, loc_alerts = pair("alerts")
    return dict(windows=n, positive=pos, TP_full=tp, TP_local=loc_tp,
                alerts_full=alerts, alerts_local=loc_alerts,
                MAE_12h=ratio(loc_err - err, n),
                POD_within12h=100 * ratio(loc_tp - tp, pos),
                FAR_within12h=100 * (ratio(tp, alerts) - ratio(loc_tp, loc_alerts)))


def reconstruct(weekly):
    sites = list(weekly.station.unique())
    assert len(weekly) == 4 * 8 * 53 and len(sites) == 8
    assert not weekly.duplicated(["fold", "station", "block"]).any()
    assert (weekly.positive <= weekly.windows).all()
    source = pd.MultiIndex.from_product([sites, range(53)])
    groups, rows = [], []
    for days in (7, 14):
        pooled = np.zeros((2001, 8, len(FIELDS)))
        for j, year in enumerate(range(2017, 2021), 1):
            annual = weekly[weekly.fold == f"y{year}"].set_index(["station", "block"])
            totals = annual.loc[source, FIELDS].to_numpy(float).reshape(8, 53, -1)
            if days == 14:
                totals = np.add.reduceat(totals, np.arange(0, 53, 2), axis=1)
            # The initial all-ones row gives the estimate without resampling.
            # Calendar blocks are sampled within test year and shared across sites and models.
            nblocks = totals.shape[1]
            rng = np.random.default_rng(7737 + days * 24 + 701 * j)
            weights = np.vstack([np.ones(nblocks),
                                 rng.multinomial(nblocks, np.ones(nblocks) / nblocks, size=2000)])
            pooled += (weights @ totals).transpose(1, 0, 2)
            if days == 7:
                for fit in FITS:
                    groups.append(dict(scope="year", label=str(year), fit=fit,
                                       **scores(totals.sum(axis=(0, 1)), fit)))
        for fit in FITS:
            if days == 7:
                for i, site in enumerate(sites):
                    groups.append(dict(scope="station", label=site, fit=fit,
                                       **scores(pooled[0, i], fit)))
            for size in (0, 1, 2):
                for removed in combinations(sites, size):
                    keep = [i for i, site in enumerate(sites) if site not in removed]
                    result = scores(pooled[:, keep].sum(axis=1), fit)
                    row = dict(omitted=" + ".join(sorted(removed)) if size else "none",
                               n_removed=size, days=days, fit=fit,
                               **{k: float(val[0]) for k, val in result.items()})
                    for metric in METRICS:
                        values = result[metric][1:]
                        assert np.isfinite(values).all()
                        row[metric + "_lo"], row[metric + "_hi"] = np.quantile(values, [0.025, 0.975])
                    rows.append(row)
    results = {"Station_and_year": pd.DataFrame(groups), "Pair_omission": pd.DataFrame(rows)}
    for table in results.values():
        for key in ["windows", "positive"]:
            table[key] = table[key].astype(int)
    return results


def verify(path):
    if path.is_dir():
        def read(name):
            return pd.read_csv(path/(name+'.csv'),float_precision="round_trip")
        reconstructed = reconstruct(read("Weekly_totals"))
        by_group = reconstructed["Station_and_year"]
        cases = reconstructed["Pair_omission"]
        original = cases[cases.fit == "original"].set_index(["omitted", "days"])
        for r in read(PREFIX + "Station_omission").itertuples():
            p = original.loc[(r.omitted, r.block_days)]
            np.testing.assert_allclose([p[r.metric], p[r.metric + "_lo"], p[r.metric + "_hi"]],
                                       [r.change, r.lo95, r.hi95], atol=1e-8, rtol=1e-8)

        for fit in FITS:
            s = by_group[(by_group.scope == "station") & (by_group.fit == fit)].set_index("label")
            selected = s.loc[["Hwy10", "Fletchers"]]
            gain = s.TP_full - s.TP_local
            print(f"{fit}: share of crossing windows at Hwy10 and Fletchers "
                  f"{100 * selected.positive.sum() / s.positive.sum():.3f}%, share of net extra hits "
                  f"{100 * gain.loc[selected.index].sum() / gain.sum():.3f}%")
            for days in (7, 14):
                pairs = cases[(cases.n_removed == 2) & (cases.days == days) & (cases.fit == fit)]
                assert len(pairs) == pairs.omitted.nunique() == 28
                cut = pairs[pairs.omitted == "Fletchers + Hwy10"].iloc[0]
                print(f"  {days} days, remaining {cut.windows} windows ({cut.positive} positive).")
                for metric in METRICS:
                    print(f"    {metric} {cut[metric]:+.4f} "
                          f"[{cut[metric+'_lo']:+.4f}, {cut[metric+'_hi']:+.4f}]")
                for m in METRICS[:2]:
                    overlap = pairs[(pairs[m + "_lo"] <= 0) & (pairs[m + "_hi"] >= 0)]
                    print(f"    {m} intervals covering zero out of 28 pairs: {len(overlap)}")
    else:
        raise NotADirectoryError(path)
    return reconstructed


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("--out", type=Path, help="New directory for the recalculated tables")
    args = parser.parse_args()
    tables = verify(args.tables)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        for key, frame in tables.items():
            frame.to_csv(args.out / (key + ".csv"), index=False, lineterminator="\n", float_format="%.12g")
