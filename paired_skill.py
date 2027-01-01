"""V17 paired statistics. Rebuild from the local forecast export, with no archived results as input."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import io
import json

import numpy as np
import pandas as pd

if not __debug__:
    raise SystemExit('Run without -O to keep all verification checks enabled.')

YEARS = ['y2017', 'y2018', 'y2019', 'y2020']

SITES = ['MGCC', 'Old Derry', 'Levi', 'Fletchers', 'Belfountain',
         'Silver', 'Cataract', 'Hwy10']
COHORTS = ['common', 'station']
DAYS = [7, 14]
SEEDS = [42, 43, 45, 46, 47, 48, 49, 50, 51]
N_DRAW = 2000
STATS = ['MAE_skill_1_pct', 'MAE_skill_12_pct', 'change_pp',
         'MSE_skill_1_pct', 'MSE_skill_12_pct', 'MSE_change_pp',
         'MAE_diff_12_mgL']


def close(x, y, tol=2e-8):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol, equal_nan=False)


def compare(new, stored):
    pd.testing.assert_frame_equal(new, stored, check_dtype=False,
                                  check_exact=False, rtol=0, atol=2e-8)


def statistics(mae, ref_mae, mse, ref_mse):
    """Last axis indexes leads 1 and 12. The persistence errors are paired."""
    assert np.all(ref_mae > 0) and np.all(ref_mse > 0)
    a = 100 * (1 - mae / ref_mae)
    b = 100 * (1 - mse / ref_mse)
    out = np.column_stack((a, a[:, 1] - a[:, 0], b, b[:, 1] - b[:, 0],
                           mae[:, 1] - ref_mae[:, 1]))
    assert np.isfinite(out).all()
    return out


def from_annual_tables(load):
    """Recover annual points from seed-averaged errors in Site_scores."""
    q = load('S05/Site_scores.csv')
    q = q.loc[(q.part == 'test') & (q.subset == 'all') & q.fold.isin(YEARS)
              & q.h.isin([1, 12]) & q.model.isin(['CNN_GRU', 'Persistence'])]
    idx = ['fold', 'station', 'cohort', 'h']
    order = pd.MultiIndex.from_product([YEARS, SITES, COHORTS[::-1], [1, 12]],
                                       names=idx)
    def records(model):
        s = q.loc[q.model == model].set_index(idx, verify_integrity=True)
        assert len(s) == len(order)
        return s.loc[order]
    a = records('CNN_GRU')
    b = records('Persistence')
    assert (a.n_runs == len(SEEDS)).all() and (b.n_runs == 1).all()
    assert np.array_equal(a.n, b.n) and np.array_equal(a.n.values[::2], a.n.values[1::2])
    def leads(x):
        return x.to_numpy(float).reshape(-1, 2)
    # E[RMSE^2] from the seed mean and sample SD of RMSE.
    sq = a.RMSE**2 + (len(SEEDS)-1)/len(SEEDS) * a.RMSE_seed_sd**2
    v = statistics(leads(a.MAE), leads(b.MAE), leads(sq), leads(b.RMSE**2))
    close(v[:, :2], 100 * leads(a.MAE_skill))
    close(v[:, 3:5], 100 * leads(a.MSE_skill))
    frame = a.iloc[::2].reset_index()[idx[:3] + ['n']]
    frame.columns = ['year', 'station', 'cohort', 'origins']
    frame = frame[['year', 'cohort', 'station', 'origins']].copy()
    frame[STATS] = v
    c = frame[frame.cohort == 'common'].groupby('year').origins
    assert (c.nunique() == 1).all()
    return frame


def paired(annual, draws):
    """Recompute point estimates, paired changes and percentile intervals."""
    assert len(annual) == 64 and len(draws) == 64000
    assert np.isfinite(draws[STATS].to_numpy()).all()
    close(draws.change_pp, draws.MAE_skill_12_pct - draws.MAE_skill_1_pct)
    close(draws.MSE_change_pp, draws.MSE_skill_12_pct - draws.MSE_skill_1_pct)
    observed = annual.groupby(['cohort', 'station'])[STATS].mean()
    samples = draws.set_index(['cohort', 'block_days', 'station', 'draw'],
                              verify_integrity=True).sort_index()
    rows = []
    for cohort in COHORTS:
        for days in DAYS:
            ix = pd.MultiIndex.from_product([[cohort], [days], SITES, range(1, N_DRAW+1)])
            by_site = samples.loc[ix, STATS].to_numpy(float).reshape(8, N_DRAW, len(STATS))
            point = observed.loc[cohort].loc[SITES].to_numpy(float)
            # Station and network quantiles come from draws. Average the
            # eight paired estimates in each draw before the network quantiles.
            group = np.concatenate((by_site, by_site.mean(axis=0, keepdims=True)))
            point = np.vstack((point, point.mean(0)))
            for site, vals, est in zip(SITES + ['network'], group, point):
                lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
                row = dict(cohort=cohort, station=site, block_days=days)
                for k, p, l, h in zip(STATS, est, lo, hi):
                    row[k], row[k + '_lo'], row[k + '_hi'] = p, l, h
                rows.append(row)
    return pd.DataFrame(rows)


def check_pairs(load, result):
    p = load('S05/Rolling_paired.csv')
    p = p[(p.A == 'Persistence') & (p.B == 'CNN_GRU') & (p.h == 12)].copy()
    p['block_days'] = p.block_h // 24
    x = result.merge(p, on=['cohort', 'station', 'block_days'], validate='one_to_one')
    assert len(x) == 36
    # The published contrast in Rolling_paired runs in the opposite direction.
    close(x.MAE_diff_12_mgL, -x.dMAE)
    close(x.MAE_diff_12_mgL_lo, -x.dMAE_hi)
    close(x.MAE_diff_12_mgL_hi, -x.dMAE_lo)
    for co in COHORTS:
        s = result.loc[(result.cohort == co) & (result.block_days == 7)]
        sites = s[s.station != 'network']
        counts = ((sites.change_pp > 0).sum(), (sites.MAE_skill_12_pct > 0).sum())
        both = result[(result.cohort == co) & (result.station == 'network')]
        print(co, 'sites with increased MAE skill and positive 12 h MAE skill, respectively:', counts[0], counts[1])
        cols = ['block_days', 'MAE_skill_1_pct', 'MAE_skill_12_pct', 'change_pp',
                'change_pp_lo', 'change_pp_hi']
        print(both[cols].round(4).to_string(index=False))


def station_contrasts(load):
    """Pair the observed series descriptor with each forecast outcome."""
    x = load('S08/Station_features.csv')
    y = load('S05/Station_rolling.csv')
    a = load('S08/Associations.csv')
    keys = ['cohort', 'station']
    ix = pd.MultiIndex.from_product([COHORTS, SITES], names=keys)
    out = x.set_index(keys, verify_integrity=True).loc[ix, ['raw_rho_12']].copy()
    y = y.loc[(y.subset == 'all') & y.h.isin([1, 12])].set_index(
        ['model', 'h'] + keys, verify_integrity=True).sort_index()
    for model in ['Persistence', 'CNN_GRU']:
        s = y.loc[model]
        for h in [1, 12]:
            out[f'{model}_NSE_{h}'] = s.loc[h].NSE
        out[model + '_loss'] = s.loc[1].NSE - s.loc[12].NSE
    out['CNN_GRU_MAE_skill_12_pct'] = 100 * y.loc[('CNN_GRU', 12)].MAE_skill
    assert np.isfinite(out.to_numpy()).all()
    for cohort in COHORTS:
        d = out.loc[cohort]
        assert len(d) == 8
        rho = d.raw_rho_12.rank()
        cols = ['Persistence_loss', 'CNN_GRU_loss', 'CNN_GRU_MAE_skill_12_pct']
        coeff = [rho.corr(d[name].rank()) for name in cols]
        ref = a[(a.fold == 'equal_year') & (a.subset == 'all') &
                (a.model == 'CNN_GRU') & (a.cohort == cohort) &
                (a.descriptor == 'raw_rho_12')].set_index('outcome', verify_integrity=True)
        close(coeff[1:], ref.loc[['drop_NSE', 'MAE_skill_12'], 'spearman'])
        print(cohort, 'Spearman correlations for', ', '.join(cols),
              ' '.join(f'{value:.6f}' for value in coeff))
    return out.reset_index()

def regenerate(predictions):
    """Optional private computation from hourly station predictions.

    Only the site-year summaries and four-year bootstrap estimates are
    returned. Error sums and predictions stay in memory during this step.
    """
    rows = []
    results = {}
    with ZipFile(predictions) as z:
        cfg = json.loads(z.read('Experiment.json'))
        assert cfg['seeds'] == SEEDS and cfg['stations'] == SITES
        assert list(cfg['design']) == ['fixed'] + YEARS
        for j, year in enumerate(YEARS, 1):
            spec = cfg['design'][year]
            start = np.datetime64(spec['test_start'])
            stop = np.datetime64(spec['test_stop_exclusive'])
            assert start == np.datetime64(f'{year[1:]}-04-01')
            assert int((stop - start)/np.timedelta64(1,'h')) == spec['test_hours']
            # Independent calendars across test years. Draws within one
            # calendar are shared by all stations, cohorts, leads and models.
            weights = {}
            for days in DAYS:
                width = days * 24
                k = (spec['test_hours'] + width - 1) // width
                gen = np.random.default_rng(7737 + width + 701*j)
                counts = gen.multinomial(k, np.full(k, 1/k), size=N_DRAW)
                weights[days] = np.vstack((np.ones(k), counts))
            common = None
            for site in SITES:
                with np.load(io.BytesIO(z.read(f'{year}/test/{site}.npz')),
                             allow_pickle=False) as m:
                    time = m['issue_time']
                    hours = ((time - start)/np.timedelta64(1, 'h')).astype(int)
                    assert np.array_equal(time, start + hours.astype('timedelta64[h]'))
                    assert (np.diff(hours) > 0).all()
                    assert hours.min() >= 0 and hours.max() + 12 <= spec['test_hours']
                    mask = m['common'].astype(bool)
                    if common is None:
                        common = time[mask]
                    assert len(common) == spec['test_common']
                    assert np.array_equal(time[mask], common)
                    y = m['actual'][:, [0, 11]]
                    ref = m['Persistence_0'][:, [0, 11]]
                    assert np.array_equal(ref[:, 0], m['last_chloride'])
                    assert np.array_equal(ref[:, 0], ref[:, 1])
                    base = ref - y
                    err = np.stack([m['CNN_GRU_' + str(s)][:, [0, 11]] for s in SEEDS],
                                   axis=-1) - y[..., None]
                # Averaging seed errors before summation equals averaging
                # skill after computing it per seed. Persistence is shared.
                a = np.column_stack((np.ones(len(y)), np.abs(err).mean(2), np.abs(base),
                                     (err**2).mean(2), base**2))
                assert np.isfinite(a).all()
                for cohort in COHORTS[::-1]:
                    take = mask if cohort == 'common' else np.ones(len(time), dtype=bool)
                    for days in DAYS:
                        w = weights[days]
                        totals = np.zeros((w.shape[1], a.shape[1]))
                        np.add.at(totals, hours[take] // (24*days), a[take])
                        b = w @ totals
                        assert (b[:, 0] > 0).all()
                        # Common denominators cancel in paired error ratios.
                        vals = statistics(b[:, 1:3], b[:, 3:5], b[:, 5:7], b[:, 7:9])
                        vals[:, -1] /= b[:, 0]
                        if days == 7:
                            rows.append((year, cohort, site, int(take.sum()), *vals[0]))
                        else:
                            close(vals[0], rows[-1][4:])
                        results[cohort, days, site, year] = vals[1:]
    annual = pd.DataFrame(rows, columns=['year', 'cohort', 'station', 'origins'] + STATS)
    parts = []
    for co in COHORTS:
        for days in DAYS:
            for site in SITES:
                v = np.mean([results[co, days, site, f] for f in YEARS], axis=0)
                ids = pd.DataFrame(dict(cohort=co, station=site, block_days=days,
                                        draw=np.arange(1, N_DRAW + 1)))
                ids[STATS] = v
                parts.append(ids)
    return annual, pd.concat(parts, ignore_index=True)


