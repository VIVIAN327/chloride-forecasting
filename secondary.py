"""Post-training analyses. Run in a private stage, with authorized local inputs only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
W, O = ROOT/'work', ROOT/'outputs'
D, F = W/'day3', W/'rebuild/features.csv'
J, M = W/'day5', W/'mechanisms'
V, E = W/'revision', W/'event_mechanisms'
OUT = O/'Secondary'
PRED = O/'Day3_Seeds_Rolling/Predictions.zip'
MODES = ['history', 'support', 'pooled', 'weather', 'hydrology', 'topology',
         'urban', 'selection', 'imputation', 'windows', 'smoke']


def smoke():
    """No files, no fitting. Check window alignment and recession routing numerically."""
    import numpy as np
    from types import SimpleNamespace
    sys.path[:0] = [str(J/'windows'), str(W/'baseflow_ext')]
    from window_data import build
    from verify import filter_q
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.1, 2, (99, 24))
    raw[6:8, 3] = np.nan
    logs = np.arange(24) % 2 == 0
    def encode(x):
        y = x.copy()
        y[..., logs] = np.log1p(y[..., logs])
        return y
    t = SimpleNamespace(logged=logs, ml_median=np.nanmedian(encode(raw[:60]), axis=0),
                        offset=np.zeros(24), scale=np.ones(24))
    filled = raw.copy()
    med = t.ml_median.copy()
    med[logs] = np.expm1(med[logs])
    filled = np.where(np.isfinite(filled), filled, med)
    d = SimpleNamespace(columns=[f'Example{i}_{k}' for i in range(8) for k in ['Cl','Ta','Q']],
                        cnn=encode(filled).astype('float32'), transforms=t, raw=raw)
    for width in [1,3,5]:
        z = build(d, width)
        assert z.shape == (len(raw)-47,48,24)
        for i in range(len(z)):
            n = filled[i:i+48].copy()
            for k in range(48):
                n[k,::3] = filled[i+max(0,k-width+1):i+k+1,::3].mean(0)
            np.testing.assert_allclose(z[i], encode(n), rtol=1e-6, atol=1e-7)
    q = rng.uniform(0.1, 2, 91)
    q[43:46] = np.nan
    for b in [.5,.65,.8]:
        result = filter_q(q, .97, b)
        assert np.array_equal(np.isnan(q), np.isnan(result))
        ok = np.isfinite(q)
        assert ((result[ok]>=0)&(result[ok]<=q[ok])).all()
        np.testing.assert_array_equal(filter_q(q[:70], .97, b), result[:70])
    print('PASS: synthetic 1/3/5-hour sequences, unchanged other channels, missing-value '
          'handling, filter bounds and truncation invariance. No study records accessed.')


def main():
    if not __debug__:
        raise SystemExit('Do not disable assertions.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=MODES)
    p.add_argument('--tf', default=sys.executable, help='TensorFlow Python executable for neural work')
    p.add_argument('--plan', action='store_true', help='List ordered scripts and required inputs, without reading data')
    a = p.parse_args()
    if a.step == 'smoke':
        if a.plan:
            print('Synthetic checks: work/day5/windows/window_data.py and work/baseflow_ext/verify.py')
            return
        return smoke()
    if not a.plan and not (ROOT/'PRIVATE_RUN').is_file():
        raise SystemExit('Use study.py stage to create a private scratch workspace first.')
    def need(*files):
        for f in files:
            if a.plan:
                print('Requires', f.relative_to(ROOT))
            elif not f.is_file():
                raise SystemExit(f'Missing {f.relative_to(ROOT)}. See docs/SECONDARY.md.')
    def call(path,*args,tf=False,cwd=ROOT):
        if not path.is_file():
            raise SystemExit(f'Missing code: {path.relative_to(ROOT)}')
        if a.plan:
            print('TF' if tf else 'analysis', path.relative_to(ROOT),
                  *(x.relative_to(ROOT) for x in args))
            return
        cwd.mkdir(exist_ok=True, parents=True)
        env = dict(os.environ, PYTHONHASHSEED='42', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
        exe = a.tf if tf else sys.executable
        if not Path(exe).is_absolute() and Path(exe).is_file():
            exe = str(Path(exe).resolve())
        subprocess.run([exe,'-B','-X','utf8',str(path),*map(str,args)], check=True, cwd=cwd, env=env)
    if a.step == 'topology':
        need(ROOT/'inputs/catchments.gpkg')
        return call(M/'topology.py')
    need(F,D/'experiment.json')
    if a.step=='history':
        return call(V/'history_width.py', F, cwd=OUT)
    if a.step=='support':
        need(D/'scores/y2020_station_summary.csv')
        if not PRED.is_file():
            call(D/'export_pred.py')
        return call(V/'support_checks.py', F, PRED, OUT)
    if a.step=='pooled':
        need(OUT/'Initial_state.csv',O/'Day4_Interpretation/Threshold_check.csv',
             W/'seed_dynamics/results/hourly_runs.csv',W/'seed_dynamics/results/warning640_runs.csv')
        return call(V/'pool_checks.py')
    if a.step=='weather':
        need(D/'scores/y2020_station_summary.csv', W/'reextract/data/grid_hourly_signed.csv',
             W/'metcheck/gt_6152695.json', W/'reextract/tp_228.das')
        for script in ['audit_weather','score','summarize','bootstrap','event_contrasts','sensitivity']:
            call(E/(script+'.py'))
        return
    if a.step=='hydrology':
        need(*(W/'rebuild'/n for n in ['budget_Q.csv','counts.csv','parameters.csv',
                                        'assumed_alpha.csv','segments.csv','alpha.csv','flux_CI.csv']))
        need(W/'reextract/data/station_grid.csv',W/'reextract/data/grid_hourly_signed.csv')
        call(W/'baseflow_ext/verify.py')
        return call(M/'hydro.py')
    if a.step=='urban':
        need(ROOT/'inputs/catchments.gpkg', ROOT/'inputs/CVC_ELC_2026.gpkg',M/'annual_features.csv',
             D/'intervals/rolling_decline.csv', W/'rebuild/hourly_budget.csv')
        for script in ['landyear','urban','precision','compare_skill','lags','limbs']:
            call(M/(script+'.py'))
        return call(V/'urban_contrast.py', F, cwd=OUT)
    need(D/'scores/y2020_station_summary.csv')
    branch = J/a.step
    if a.step=='selection':
        call(branch/'selection.py',tf=True)
        call(branch/'measure.py')
        call(branch/'figure.py')
    elif a.step=='imputation':
        call(branch/'run.py',tf=True)
    elif a.step=='windows':
        call(branch/'prepare.py')
        call(branch/'dispatch.py',tf=True)
        for script in ['paired_check','score','Window_contrast']:
            call(branch/(script+'.py'))


if __name__ == '__main__':
    main()
