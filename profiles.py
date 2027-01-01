"""Equal-year reconstruction of the twelve-lead profiles from freshly generated scores."""
import numpy as np
import pandas as pd

if not __debug__:
    raise SystemExit("Run Python without -O so that all checks are active.")

METHODS = ['AR48', 'CNN_GRU', 'Persistence', 'Ridge',
           'WaterQualityDL', 'XGBoost', 'iDiffTransformer']
YEARS = ['y2017','y2018','y2019','y2020']
SITES = ['Belfountain', 'Cataract', 'Fletchers', 'Hwy10',
         'Levi', 'MGCC', 'Old Derry', 'Silver']
METRICS = ['NSE', 'MAE', 'MAE_skill']

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-9, equal_nan=False)


def rebuild(load):
    """Reconstruct performance by station and lead from annual test records."""
    table = load('S05/Site_scores.csv')
    selected = table.query('part=="test" and fold!="fixed" and cohort=="common" and subset=="all"')
    keys = ['fold', 'station', 'model', 'h']
    all_keys = pd.MultiIndex.from_product(
        [list(YEARS), SITES, METHODS, range(1, 13)], names=keys)
    scores = selected.set_index(keys, verify_integrity=True).sort_index()
    assert scores.index.equals(all_keys.sort_values())
    scores = scores.reset_index()
    assert scores.groupby("fold").n.nunique().eq(1).all()
    assert (scores.n_runs == np.where(scores.model.isin(['Persistence', 'AR48', 'Ridge']), 1, 9)).all()
    # Each model is evaluated on the same observed chloride series at a given
    # station, year and lead. Persistence is deterministic at those origins.
    group = ['fold', 'station', 'h']
    ref = scores.loc[scores.model == 'Persistence', group + ['MAE', 'obs_sd']]
    scores = scores.merge(ref, on=group, suffixes=('', '_ref'), validate='many_to_one')
    close(scores.obs_sd, scores.obs_sd_ref)
    assert (scores.MAE_ref > 0).all() and (scores.obs_sd > 0).all()
    skill = 1 - scores.MAE / scores.MAE_ref
    close(skill, scores.MAE_skill)
    # RMSE_seed_sd is a sample SD. Recover mean squared RMSE across seeds
    # before dividing by the population variance of the common observations.
    assert scores.RMSE_seed_sd.isna().equals(scores.n_runs == 1)
    mse = scores.RMSE ** 2 + scores.RMSE_seed_sd.fillna(0) ** 2 * (scores.n_runs - 1) / scores.n_runs
    close(1 - mse / scores.obs_sd ** 2, scores.NSE)
    scores['MAE_skill'] = skill
    # Annual site scores already average seeds. Give each test year one vote,
    # then each site one vote. Average the ratios, not the error totals.
    by_site = scores.groupby(['model', 'station', 'h'])[METRICS].mean()
    expected = (load('S05/Station_rolling.csv').query('cohort=="common" and subset=="all"')
                .set_index(['model', 'station', 'h'], verify_integrity=True).sort_index())
    assert by_site.index.equals(expected.index)
    close(by_site.values, expected[METRICS].values)
    network = by_site.groupby(level=['model', 'h']).mean()
    result = pd.concat([by_site.loc['CNN_GRU'].reset_index(),
                        network.loc['CNN_GRU'].reset_index().assign(station='network')],
                       ignore_index=True)[['station', 'h'] + METRICS]
    assert result.shape == (108, 5)
    return result, scores, by_site, network


