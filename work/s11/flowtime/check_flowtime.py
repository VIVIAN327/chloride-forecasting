"""Review 2.12: common-hour and timing sensitivity at MGCC and Old Derry.

python -B check_flowtime.py --features features.csv --discharge budget_Q.csv --out audit

Requires Python 3.10+, numpy and pandas. The original restricted records are not
included. Only site summaries and contrasts are written. No change to forecasts.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

SITES = ["MGCC", "Old Derry"]
HOURS = [-6, -3, -1, 0, 1, 3, 6]
NBOOT = 2000
START, END = "2019-06-18 03:00", "2021-04-07 23:00"


def checked_frame(path):
    x = pd.read_csv(path, index_col=0, parse_dates=[0], float_precision="round_trip").loc[START:END]
    if not x.index.equals(pd.date_range(START, END, freq="h")):
        raise ValueError("Expected complete fixed-test calendar")
    return x


def estimate(x, block_h):
    """Paired resampling on the calendar grid. Re-use the S9 weight schedule."""
    k = (len(x) + block_h - 1) // block_h
    w = np.random.default_rng(7737+block_h).multinomial(k, np.full(k, 1/k), size=NBOOT)
    w = np.vstack([np.ones(k), w])
    valid = np.isfinite(x)
    cuts = np.arange(0, len(x), block_h)
    n = w @ np.add.reduceat(valid.astype(float), cuts, axis=0)
    sums = w @ np.add.reduceat(np.where(valid, x, 0), cuts, axis=0)
    if (n < 1).any():
        raise ValueError("Empty block resample")
    return dict(calendar_blocks=k, block_hours=block_h, replicates=NBOOT), n[0].astype(int), sums / n


def interval(key, series):
    low, high = np.quantile(series[1:], [.025, .975])
    return {key: series[0], key + "_lo95": low, key + "_hi95": high}


def run(args):
    c, q = checked_frame(args.features), checked_frame(args.discharge)
    all_sites = [col[:-2] for col in q if col.endswith("_Q")]
    if len(all_sites) != 8:
        raise ValueError("Expected eight budget series")
    values = {(s,h): 86.4 * c[s+"_Cl"] * q[s+"_Q"].shift(-h) for s in all_sites for h in HOURS}
    full_grid = pd.DataFrame(values)
    table = full_grid[[(s,h) for s in SITES for h in HOURS]]
    common = table.notna().all(axis=1)
    zero = table[[(s,0) for s in SITES]]
    # S01 shifted the full record and then restricted the concentration hour
    # to the fixed test. Reconstruct that check independently. The new analysis
    # above first restricts the calendar so that both variables stay in bounds.
    full = pd.read_csv(args.discharge, index_col=0, parse_dates=[0], float_precision="round_trip")
    lag_rows=[]
    for s in all_sites:
        for h in HOURS:
            if h == 0:
                continue
            alternate = 86.4 * c[s+"_Cl"] * full[s+"_Q"].shift(-h).reindex(c.index)
            aligned = pd.concat([full_grid[s,0], alternate], axis=1).dropna()
            lag_rows.append(dict(station=s,alt=f"Q_at_t{h:+d}h",n=len(aligned),
                                 original_mean_common=aligned.iloc[:,0].mean(),alt_mean_common=aligned.iloc[:,1].mean()))
    out, comparison, all_rows = [], [], []
    for block in (168,336):
        # Each site retains its own fixed set valid for all seven offsets.
        # A separate all-eight-station check restricts every site to identical hours.
        for label in ("each_site_all_offsets", "eight_sites_all_offsets"):
            for s in all_sites:
                keep = (full_grid[s] if label == "each_site_all_offsets" else full_grid).notna().all(axis=1)
                grid = full_grid[s].where(keep)
                cfg, n, boot = estimate(grid.to_numpy(), block)
                zero_series = boot[:,list(grid.columns).index(0)]
                for h, cnt, series in zip(grid.columns, n, boot.T):
                    all_rows.append(dict(**cfg, support=label, site=s, q_offset_hours=h, n=int(cnt),
                                        **interval("rate_kg_day", series),
                                        **interval("shift_minus_zero_pct",100*(series/zero_series-1))))
        for label, data in [("site_specific_zero",zero),
                            ("both_sites_zero",zero.where(zero.notna().all(axis=1))),
                            ("both_sites_all_offsets",table.where(common))]:
            cfg, n, boot = estimate(data.to_numpy(), block)
            est = dict(zip(data.columns, boot.T))
            for cnt, (s,h), series in zip(n, data.columns, boot.T):
                row = dict(**cfg, support=label, site=s, q_offset_hours=h, n=int(cnt),
                           **interval("rate_kg_day", series),
                           **interval("shift_minus_zero_pct", 100 * (series/est[s,0] - 1)))
                out.append(row)
            if label == "site_specific_zero":
                continue
            if len(set(n)) != 1:
                raise ValueError("Paired support mismatch")
            shifts = HOURS if label == "both_sites_all_offsets" else [0]
            for i in shifts:
                for j in shifts:
                    m, o = est["MGCC",i], est["Old Derry",j]
                    comparison.append(dict(**cfg, support=label, n=int(n[0]),
                                      mgcc_q_offset_hours=i, old_derry_q_offset_hours=j,
                                      **interval("mgcc_minus_old_derry_kg_day",m-o),
                                      **interval("mgcc_over_old_derry",m/o)))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("Lag_means",lag_rows),("Rates",out),("Contrasts",comparison),("Eight_sites",all_rows)]:
        pd.DataFrame(rows).to_csv(args.out/(name+".csv"),index=False,float_format="%.12g")
    print("Aggregate rates for eight sites and paired contrasts for MGCC and Old Derry exported.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["features","discharge","out"]:
        parser.add_argument("--"+field, required=True, type=Path)
    run(parser.parse_args())
