"""Quality control of the Fletchers records. Only aggregate data are written.

Use Python 3.10+, numpy and pandas. The source workbook and run archives are
required for this audit but are not distributed. Supply the station workbook
containing the Fletchers sheet, the 24-channel model feature CSV and the rolling
experiment directory containing y2017 to y2020, with per-seed predictions.

python -B check_extremes.py --workbook RTWQ.xlsx --features features.csv --runs runs --out audit

The 6000 mg/L cutoff is diagnostic.
Removing rows from evaluation changes the sample. It neither recalibrates the
sensor nor removes exposure to those records during fitting or validation.
No model is refitted. No excluded historical seeds are read.
"""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import argparse
import re
import numpy as np
import pandas as pd

SEEDS = (42, 43, 45, 46, 47, 48, 49, 50, 51)
THRESHOLD = 6000.0
START = pd.Timestamp("2015-03-31 10:00")
END = pd.Timestamp("2021-04-01")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_quarters(path):
    with ZipFile(path) as z:
        root = ET.fromstring(z.read("xl/workbook.xml"))
        rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        paths = {x.get("Id"): x.get("Target") for x in rel}
        tab = next(x for x in root.find("{*}sheets") if x.get("name") == "Fletchers")
        rid = next(v for k, v in tab.attrib.items() if k.endswith("}id"))
        sheet = "xl/" + paths[rid].removeprefix("/xl/")
        ss = ["".join(el.itertext()) for el in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("{*}si")]
        xml = z.read(sheet)
    rx = re.compile(rb'<c r="([ABDG])([0-9]+)"([^>]*?)(?:/>|>(.*?)</c>)', re.S)
    titles = {}
    cells = {}
    for c in rx.finditer(xml):
        code, number, attrs, body = c.groups()
        if not body:
            continue
        num = int(number)
        val = body.partition(b"<v>")[2].partition(b"</v>")[0]
        check(b"<f" not in body, "Formulae need a separate review")
        if num == 1:
            titles[code] = ss[int(val)].strip() if b't="s"' in attrs else val.decode().strip()
            continue
        if not val:
            continue
        if b't="s"' in attrs:
            check(ss[int(val)].strip() in ("", ".", "---"), "Check nonnumeric flag")
            continue
        check(b't="e"' not in attrs and b't="str"' not in attrs, "Unexpected cell type")
        cells.setdefault(num, [np.nan] * 4)[b"ABDG".index(code)] = float(val)
    check(titles == {b"A": "date", b"B": "time", b"D": "Chloride (mg/L)",
                     b"G": "Specific Conductivity (uS/cm)"}, "Workbook schema differs")
    x = pd.DataFrame(list(cells.values()), columns=["day", "time", "cl", "ec"])
    x.index = pd.to_datetime(x.day + x.time, unit="D", origin="1899-12-30").dt.round("s")
    x = x.loc[(x.index >= START) & (x.index < END), ["cl", "ec"]].copy()
    check(x.index.is_unique and x.index.is_monotonic_increasing, "Check timestamp order and duplicates")
    x.cl = x.cl.where(x.cl > 0)
    return x


def raw_summary(quarters, cl):
    q = quarters.loc["2017-04-01":].copy()
    h = cl.loc["2017-04-01":]
    above = h > THRESHOLD
    peak = q.loc[q.index.floor("h") == h.idxmax()]
    extreme = q.loc[q.index.floor("h").isin(h.index[above])]
    group = extreme.groupby(extreme.index.floor("h"))
    full = group[["cl", "ec"]].count().eq(4).all(axis=1)
    times = pd.Series(extreme.index.minute, index=extreme.index)
    grid = times.groupby(times.index.floor("h")).apply(lambda x: tuple(x) == (0, 15, 30, 45))
    check((extreme.index.second == 0).all(), "Check 15-minute timestamps")
    paired = q.dropna()
    return dict(period="2017-04-01 to 2021-03-31", threshold_strict_gt_mg_L=THRESHOLD,
                n_valid_hourly=int(h.count()), n_hourly_above=int(above.sum()),
                n_observed_contiguous_runs=int((above & ~above.shift(1, fill_value=False)).sum()),
                n_above_hours_four_quarter_pairs=int((full & grid).sum()),
                n_paired_quarters=int(len(paired)), n_quarters_above=int((q.cl > THRESHOLD).sum()),
                n_quarters_positive_cl_missing_ec=int((q.cl.notna() & q.ec.isna()).sum()),
                n_distinct_ec=int(paired.ec.nunique()),
                n_distinct_ec_multiple_cl=int((paired.groupby("ec").cl.nunique() > 1).sum()),
                peak_hour_mean_mg_L=h.max(), peak_hour_n=int(peak.cl.count()),
                peak_hour_quarter_min_mg_L=peak.cl.min(), peak_hour_quarter_max_mg_L=peak.cl.max(),
                mean_ec_at_peak_hour_uS_cm=peak.ec.mean(),
                min_hour_mean_ec_when_cl_above_uS_cm=group.ec.mean().min(),
                max_hour_mean_ec_when_cl_above_uS_cm=group.ec.mean().max())


def run(args):
    feats = pd.read_csv(args.features, index_col=0, parse_dates=[0], float_precision="round_trip")
    feats = feats.loc[feats.index < END]
    check(feats.index.equals(pd.date_range(START, END, freq="h", inclusive="left")), "Hourly clock")
    cl = feats.Fletchers_Cl
    raw = read_quarters(args.workbook)
    hourly = raw.cl.groupby(raw.index.floor("h")).mean().reindex(cl.index)
    check(np.allclose(hourly, cl, rtol=0, atol=1e-8, equal_nan=True), "Hourly chloride mismatch")
    meta = raw_summary(raw, cl)
    # Fletchers coverage summaries, always computed on the authorized series.
    rolling=cl.loc["2017-04-01":]
    cold=rolling.index.month.isin([11,12,1,2,3,4])
    for label, subset in [("cold",rolling[cold]),("warm",rolling[~cold])]:
        meta[label+"_hours"]=len(subset)
        meta[label+"_missing"]=int(subset.isna().sum())
    fixed=pd.read_csv(args.features,index_col=0,parse_dates=[0],float_precision="round_trip").Fletchers_Cl.loc["2019-06-18 03:00":"2021-04-07 23:00"]
    above=int(fixed.gt(640).sum())
    meta.update(fixed_hours=len(fixed),fixed_valid=int(fixed.count()),above_640=above,
                fixed_above_lower=above/len(fixed),fixed_above_upper=(above+fixed.isna().sum())/len(fixed))
    allcl = feats.filter(regex="_Cl$").to_numpy()
    check(allcl.shape[1] == 8, "Expected all eight stations")
    values = cl.to_numpy()
    masks = {"Fletchers": np.isfinite(values) & (values > 0),
             "common_8": (np.isfinite(allcl) & (allcl > 0)).all(axis=1)}
    hits = np.r_[0, np.cumsum(values > THRESHOLD)]
    counts, results = [], []
    for year in range(2017, 2021):
        runpath = args.runs / f"y{year}"
        lo, test, hi = cl.index.searchsorted(pd.to_datetime([f"{k}-04-01" for k in [year-1, year, year+1]]))
        for phase, start, stop in [("training", 0, lo), ("validation", lo, test), ("test", test, hi)]:
            candidates = np.arange(max(start, 48), stop - 11)
            groups = {}
            for name, good in masks.items():
                bad = np.r_[0, np.cumsum(~good)]
                ix = candidates[bad[candidates + 12] == bad[candidates - 1]]
                groups[name] = ix
                hist = hits[ix] > hits[ix - 48]
                targets = hits[ix + 12] > hits[ix]
                counts.append(dict(test_start_year=year, partition=phase, cohort=name,
                                   calendar_hours=int(stop - start),
                                   calendar_hours_gt6000=int(hits[stop] - hits[start]),
                                   eligible_origins=len(ix),
                                   n_origins_any_history_gt6000=int(hist.sum()),
                                   n_origins_any_target_gt6000=int(targets.sum()),
                                   n_origins_any_history_or_target_gt6000=int((hist | targets).sum()),
                                   n_origins_lead12_target_gt6000=int((values[ix+11] > THRESHOLD).sum())))
            if phase == "training":
                continue
            starts = groups["Fletchers"]
            for seed in SEEDS:
                base = runpath / str(seed) / "predictions" / phase
                with np.load(base / "Fletchers" / "CNN_GRU.npz") as saved:
                    check(np.array_equal(saved["starts"], starts), "Eligibility differs from model")
                    check(np.array_equal(saved["issue_time"], cl.index.values[starts]), "Issue times")
                    actual, predicted = saved["actual"], saved["prediction"]
                    check(np.allclose(values[starts[:, None]+np.arange(12)], actual, rtol=0, atol=1e-8),
                          "Target values")
                if phase != "test":
                    continue
                for cohort, sub in groups.items():
                    pick = np.isin(starts, sub)
                    exposed = hits[starts] > hits[starts-48]
                    for h in (1, 5, 12):
                        ob = actual[:, h-1]
                        er = predicted[:, h-1] - ob
                        for variant, use in [("retained", pick),
                                             ("exclude_lead_target_gt6000", pick & (ob <= THRESHOLD)),
                                             ("exclude_lead_target_or_history_gt6000",
                                              pick & (ob <= THRESHOLD) & ~exposed)]:
                            mse = (er[use] ** 2).mean()
                            results.append(dict(cohort=cohort, lead_h=h, score_sample=variant,
                                                test_start_year=year, seed=seed,
                                                n=int(use.sum()), MAE_mg_L=np.abs(er[use]).mean(),
                                                RMSE_mg_L=mse**0.5, NSE=1 - mse / np.var(ob[use])))
    detail = pd.DataFrame(results)
    keys = ["cohort", "lead_h", "score_sample"]
    ann = detail.groupby(keys + ["test_start_year"], as_index=False).mean(numeric_only=True)
    ann = ann.drop(columns="seed")
    four = ann.groupby(keys, as_index=False).agg(n=("n", "sum"), MAE_mg_L=("MAE_mg_L", "mean"),
                                                RMSE_mg_L=("RMSE_mg_L", "mean"), NSE=("NSE", "mean"))
    check(four.query("cohort=='common_8'").n.nunique()==1, "Check common denominator")
    for df in [ann, four]:
        df["n"] = df["n"].astype(int)
        df["model"] = "CNN-GRU"
        df["n_seeds"] = len(SEEDS)
        df["refit"] = False
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in [("Observation_QA", pd.DataFrame([meta])), ("Split_counts", pd.DataFrame(counts)),
                     ("Annual_scores", ann), ("Rolling_scores", four)]:
        df.to_csv(args.out / f"{name}.csv", index=False, float_format="%.12g")
    print("Validated raw and hourly concentrations, eligible windows and saved validation/test labels.")
    print("Fixed-model rescoring only. Scores average seeds within years and years equally.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ["workbook", "features", "runs", "out"]:
        ap.add_argument("--" + field, type=Path, required=True)
    run(ap.parse_args())
