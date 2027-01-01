"""Rolling fixed-lead series and single-issuance threshold diagnostics.

All time labels passed to assess are fixed EST left boundaries. A positive
timing difference always means the forecast response is later. No series is
shifted before error scoring. The 640 mg/L screen is strict >, not >=.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment

LIMIT = 640.0
H = 12
HOUR = np.timedelta64(1, 'h')
NAN = float("nan")


def _rate(a, b):
    return float(a/b) if b else NAN


def _mean(v):
    return float(np.mean(v)) if len(v) else NAN


def _mae(v):
    return _mean(np.abs(v))


def _segments(t, valid):
    ids = np.flatnonzero(valid)
    if not ids.size:
        return []
    cuts = np.flatnonzero((np.diff(ids) != 1) | (np.diff(t[ids]) != HOUR))+1
    return np.split(ids, cuts)


def _stats640(obs, pred):
    tp = int((obs & pred).sum())
    fp = int((~obs & pred).sum())
    fn = int((obs & ~pred).sum())
    tn = int((~obs & ~pred).sum())
    return dict(tp640=tp, fp640=fp, fn640=fn, tn640=tn,
                pod640=_rate(tp, tp+fn), far640=_rate(fp, tp+fp),
                fpr640=_rate(fp, fp+tn), csi640=_rate(tp, tp+fp+fn),
                precision640=_rate(tp, tp+fp))


def _lag(seg, y, p, meta, profile):
    # Same common support and sign as the archived lag_reference.py.
    centers = [s[25:-25] for s in seg if len(s)>50]
    ii = np.concatenate(centers) if centers else np.empty(0,dtype=int)
    out = dict(N_lag=len(ii))
    for kind, key in [("first_difference","series"),("level","level")]:
        u = y[ii]-y[ii-1] if key=="series" else y[ii]
        uu = u - u.mean() if len(u) else u
        uu2 = np.sum(uu*uu)
        best, lag = -np.inf, NAN
        for k in range(-24,25):
            v = p[ii+k]-p[ii+k-1] if key=="series" else p[ii+k]
            vv = v - v.mean() if len(v) else v
            den = np.sqrt(uu2*np.sum(vv*vv))
            corr = float(np.sum(uu*vv)/den) if len(ii)>=3 and den>0 and np.ptp(v)>0 and np.ptp(u)>0 else NAN
            if corr > best:
                lag, best = k, corr
            profile.append(dict(**meta, series=kind, lag_h=k, n=len(ii), correlation=corr))
        out[key+"_lag_h"] = lag
        out[key+"_lag_correlation"] = float(best) if np.isfinite(best) else NAN
    out["absolute_series_lag_h"] = abs(out["series_lag_h"])
    return out


def _detect(seg, y, p, threshold, prom, distance):
    def indices(a):
        ii = find_peaks(a, height=threshold, prominence=prom, distance=distance)[0]
        return ii[(ii>=12) & (ii<len(a)-12)]
    # The same 12-hour edge trim applies for all tolerance settings.
    return [(s, indices(y[s]), indices(p[s])) for s in seg if len(s)>=25]


def _pair(ob, pr, tol):
    if not len(ob) or not len(pr):
        return {}
    delta = np.abs(ob[:,None]-pr[None,:])
    # The invalid cost exceeds the combined cost of any feasible assignment.
    row, col = linear_sum_assignment(np.where(delta<=tol,delta,1e9))
    return {int(ob[i]):int(pr[j]) for i,j in zip(row,col) if delta[i,j]<=tol}


def _score_peaks(detected, y, p, t, tol, meta, ledger=None):
    nobs = npred = 0
    lags, amps, aligned, maxima = [], [], [], []
    for s, obs, pred in detected:
        nobs += len(obs)
        npred += len(pred)
        matched = _pair(obs,pred,tol)
        for i in obs:
            j = matched.get(int(i))
            delta = j-int(i) if j is not None else NAN
            amp = float(p[s[j]] - y[s[i]]) if j is not None else NAN
            if j is not None:
                lags.append(delta)
                amps.append(amp)
            aligned.append(float(p[s[i]] - y[s[i]]))
            if ledger is not None:
                maxima.append(float(p[s[i-12:i+13]].max()-y[s[i]]))
                ledger.append(dict(**meta, status="hit" if j is not None else "miss",
                    observed_peak_start=str(t[s[i]]), observed_peak_mgL=float(y[s[i]]),
                    predicted_peak_start=str(t[s[j]]) if j is not None else "",
                    predicted_peak_mgL=float(p[s[j]]) if j is not None else NAN,
                    signed_peak_time_error_h=delta, matched_peak_error_mgL=amp,
                    error_at_observed_peak_mgL=aligned[-1],
                    neighbourhood_max_error_mgL=maxima[-1]))
        if ledger is not None:
            used = set(matched.values())
            for j in pred:
                if int(j) not in used:
                    ledger.append(dict(**meta,status="false",observed_peak_start="",
                        observed_peak_mgL=NAN,predicted_peak_start=str(t[s[j]]),
                        predicted_peak_mgL=float(p[s[j]]),signed_peak_time_error_h=NAN,
                        matched_peak_error_mgL=NAN,error_at_observed_peak_mgL=NAN,
                        neighbourhood_max_error_mgL=NAN))
    nm = len(lags)
    out = dict(observed_peaks=nobs, predicted_peaks=npred, matched_peaks=nm,
        missed_peaks=nobs-nm, false_predicted_peaks=npred-nm,
        peak_precision=_rate(nm,npred), peak_recall=_rate(nm,nobs),
        peak_csi=_rate(nm,nobs+npred-nm),
        matched_peak_time_mae_h=_mae(lags), matched_peak_time_bias_h=_mean(lags),
        matched_peak_magnitude_mae_mgL=_mae(amps), matched_peak_magnitude_bias_mgL=_mean(amps),
        time_aligned_peak_mae_mgL=_mae(aligned), time_aligned_peak_bias_mgL=_mean(aligned))
    if ledger is not None:
        out.update(all_peak_magnitude_mae_mgL=_mae(maxima),
            all_peak_magnitude_bias_mgL=_mean(maxima),
            penalized_peak_timing_mae_h=_rate(sum(abs(k) for k in lags)+13*(nobs-nm),nobs))
    return out


def _observations(starts, grid, actual, last_cl):
    """Reconstruct the union of *target* hours. Never use predictors as targets."""
    seen = np.full(len(grid),np.nan)
    for j in range(H):
        vals = actual[:,j]
        valid = np.isfinite(vals)
        where = starts[valid]+j
        prev = seen[where]
        ok = np.isfinite(prev)
        if not np.allclose(prev[ok],vals[valid][ok],rtol=1e-7,atol=1e-6):
            raise ValueError("Overlapping target observations disagree")
        seen[where] = vals[valid]
    current = np.full(len(starts),np.nan)
    i = np.flatnonzero(starts>0)
    adjacent = grid[starts[i]] - grid[starts[i]-1] == HOUR
    current[i[adjacent]]=seen[starts[i[adjacent]]-1]
    if last_cl is not None:
        a = np.asarray(last_cl,dtype=float).reshape(-1)
        if len(a)!=len(starts):
            raise ValueError("Last-chloride length differs from origin count")
        ok = np.isfinite(current) & np.isfinite(a)
        if not np.allclose(current[ok],a[ok],rtol=1e-7,atol=1e-6):
            raise ValueError("Last chloride disagrees with shared targets")
        current = np.where(np.isfinite(a) & (a>0), a, np.nan)
    return seen,current


def _episodes(starts, grid, seen, previous, common, records):
    # Censored runs remain visible. A preceding observation supplied as last_cl
    # may establish an onset at the very first target hour.
    lookup = dict(zip(starts, previous))
    up = seen>LIMIT
    for seg in _segments(grid,np.isfinite(seen)):
        v=up[seg]
        begin=np.flatnonzero(v & ~np.r_[False,v[:-1]])
        end=np.flatnonzero(v & ~np.r_[v[1:],False])
        for a,b in zip(begin,end):
            i,j = int(seg[a]), int(seg[b])
            previous_value = seen[i-1] if a>0 else lookup.get(i,NAN)
            left = not np.isfinite(previous_value) or previous_value>LIMIT
            right = (b==len(seg)-1)
            peak = i+int(np.argmax(seen[i:j+1]))
            record=dict(**common, event_id=len(records)+1,
                first_target_start=str(grid[i]), last_target_start=str(grid[j]),
                end_exclusive=str(grid[j]+HOUR), observed_hours=j-i+1,
                left_censored=bool(left),right_censored=bool(right),
                complete=not (left or right),peak_start=str(grid[peak]),
                peak_mgL=float(seen[peak]),first_index=i,last_index=j)
            records.append(record)


def _warnings(starts,grid,y,p,previous,records,common,rows,onsets):
    lookup = {int(s):i for i,s in enumerate(starts)}
    quiet = np.isfinite(previous) & (previous<=LIMIT)
    for h in range(1,H+1):
        meta = dict(**common,horizon_h=h)
        usable = np.isfinite(y[:,:h]).all(axis=1) & np.isfinite(p[:,:h]).all(axis=1)
        eligible = quiet & usable
        obs, pred = y[eligible,:h]>LIMIT, p[eligible,:h]>LIMIT
        obs_flag,pred_flag=obs.any(axis=1),pred.any(axis=1)
        hit = obs_flag & pred_flag
        d = np.argmax(pred[hit],axis=1)-np.argmax(obs[hit],axis=1)
        # One forecast origin per observed onset and h. The event starts in
        # the h-th forecast bin. Only h-1 complete hours precede that bin.
        eligible_n=exact_n=by_n=on_n=0
        for ev in records:
            if ev["left_censored"]:
                continue
            start=ev["first_index"]-h+1
            i=lookup.get(start)
            reason = "eligible"
            if i is None:
                reason="no_origin"
            elif not np.isfinite(previous[i]):
                reason="unknown_current"
            elif not usable[i]:
                reason="incomplete_prefix"
            elif not quiet[i] or (y[i,:h-1]>LIMIT).any():
                reason="earlier_exceedance"
            elif not y[i,h-1]>LIMIT:
                raise ValueError("Observed threshold crossing inconsistent with joint target matrix")
            rec=dict(**meta,event_id=ev["event_id"],observed_onset_start=ev["first_target_start"],
                     issue_time=str(grid[start]) if i is not None else "",
                     nominal_hours_before_onset=h-1,status=reason,
                     above_at_onset=None,any_by_onset=None,first_at_onset=None,
                     first_predicted_crossing_h=NAN, first_crossing_error_h=NAN)
            if reason=="eligible":
                flag=p[i,:h]>LIMIT
                first=np.flatnonzero(p[i]>LIMIT) if np.isfinite(p[i]).all() else []
                by=bool(flag.any())
                same=bool(flag[-1])
                exact=bool(same and not flag[:-1].any())
                eligible_n+=1
                by_n+=int(by)
                on_n+=int(same)
                exact_n+=int(exact)
                rec.update(above_at_onset=same,any_by_onset=by,first_at_onset=exact,
                    first_predicted_crossing_h=int(first[0]+1) if len(first) else NAN,
                    first_crossing_error_h=int(first[0]+1-h) if len(first) else NAN)
            onsets.append(rec)
        rows.append(dict(**meta, quiet_issued_windows=int(eligible.sum()),
            n_unknown_current=int((~np.isfinite(previous)).sum()),
            n_already_above=int((previous>LIMIT).sum()),
            n_quiet_incomplete=int((quiet & ~usable).sum()),
            **_stats640(obs_flag,pred_flag), issued_hit_onset_mae_h=_mae(d),
            issued_hit_onset_bias_h=_mean(d),
            observed_onsets=sum(not r["left_censored"] for r in records),
            fixed_origin_hours_before_onset=h-1, eligible_onsets=eligible_n,
            predicted_earliest_by_onset=by_n,predicted_above_at_onset=on_n,predicted_first_at_onset=exact_n,
            any_by_onset_fraction=_rate(by_n,eligible_n),above_at_onset_fraction=_rate(on_n,eligible_n),
            first_at_onset_fraction=_rate(exact_n,eligible_n)))


def assess(station,model,starts,actual,prediction,train_cl,grid,*,last_cl=None):
    """Return seven tables as lists of records. Rows are station-specific.

    starts are zero-based first-target positions within the full grid of hourly
    start labels. Optional last_cl is the latest available station concentration
    for each issuance. Supply it whenever possible to recover boundary origins.
    """
    raw_starts = np.asarray(starts)
    if raw_starts.ndim!=1 or not np.issubdtype(raw_starts.dtype,np.integer):
        raise ValueError("Expected a vector of integer first-target indices")
    starts=raw_starts.astype(np.int64)
    actual=np.asarray(actual,dtype=float)
    prediction=np.asarray(prediction,dtype=float)
    if actual.shape!=(len(starts),H) or actual.shape!=prediction.shape:
        raise ValueError("actual and prediction must each have shape [n,12]")
    if not len(starts) or starts[0]<0 or np.any(np.diff(starts)<=0):
        raise ValueError("Need nonempty, sorted, unique first-target indices")
    grid=pd.DatetimeIndex(grid)
    if grid.tz is not None or grid.hasnans or not grid.is_monotonic_increasing or not grid.is_unique:
        raise ValueError("Need increasing fixed-EST timezone-naive grid")
    grid=grid.to_numpy(dtype="datetime64[ns]")
    if starts[-1]+H>len(grid) or not np.all(grid[starts+H-1]-grid[starts]==(H-1)*HOUR):
        raise ValueError("Target window extends beyond the grid or spans a gap")
    if not np.all(grid==grid.astype('datetime64[h]')):
        raise ValueError("Grid must use whole hours")
    fit=np.asarray(train_cl,dtype=float).ravel()
    fit=fit[np.isfinite(fit)&(fit>0)]
    if not len(fit):
        raise ValueError("No training chloride for peak threshold")
    quantiles=dict(zip([.1,.85,.9,.95],np.quantile(fit,[.1,.85,.9,.95])))
    prom=max(.1*(quantiles[.9]-quantiles[.1]),1.)
    tables={k:[] for k in ("summary","peak_sensitivity","peak_events","lag_profile",
                              "events640","warning640","onsets640")}
    common=dict(station=station,model=model)
    for h in range(1,H+1):
        meta=dict(**common,horizon_h=h)
        t=grid[starts+h-1]
        y,p=actual[:,h-1],prediction[:,h-1]
        valid=np.isfinite(y)&np.isfinite(p)
        seg=_segments(t,valid)
        lag=_lag(seg,y,p,meta,tables["lag_profile"])
        detected=_detect(seg,y,p,quantiles[.9],prom,12)
        pm=_score_peaks(detected,y,p,t,12,meta,tables["peak_events"])
        hits=_stats640(y[valid]>LIMIT,p[valid]>LIMIT)
        tables["summary"].append(dict(**meta,N=int(valid.sum()),n_segments=len(seg),
            N_peak_support=sum(max(len(s)-24,0) for s in seg),
            relative_peak_threshold_mgL=float(quantiles[.9]),prominence_mgL=float(prom),
            **lag,**pm,**hits))
        if h in (1,5,12):
            for q,spacing,tols in [(.9,12,[0,1,3,6,12]),(.85,12,[12]),
                                   (.95,12,[12]),(.9,6,[12]),(.9,24,[12])]:
                det=detected if (q,spacing)==(.9,12) else _detect(seg,y,p,quantiles[q],prom,spacing)
                for tol in tols:
                    metrics=_score_peaks(det,y,p,t,tol,meta)
                    tables["peak_sensitivity"].append(dict(**meta,quantile=q,threshold_mgL=float(quantiles[q]),
                        prominence_mgL=float(prom),min_distance_h=spacing,tolerance_h=tol,**metrics))
    seen,current=_observations(starts,grid,actual,last_cl)
    _episodes(starts,grid,seen,current,common,tables["events640"])
    _warnings(starts,grid,actual,prediction,current,tables["events640"],common,
              tables["warning640"],tables["onsets640"])
    return tables
