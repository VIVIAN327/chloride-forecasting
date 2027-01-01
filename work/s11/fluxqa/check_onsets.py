"""Audit chloride event denominators using the 24-channel hourly features CSV only.
Usage: python check_onsets.py path_to_features.csv destination_directory.
The command exports station-year counts only. Counts do not pool model seeds.
Input chloride columns are named [station]_Cl in mg/L. Times label the start of each hour.
"""
from pathlib import Path
import argparse
import pandas as pd

def run(args):
    data=pd.read_csv(args.features,index_col=0,parse_dates=True).filter(regex='_Cl$')
    assert data.shape==(52790,8) and data.index.equals(pd.date_range('2015-03-31 10:00',periods=52790,freq='h'))
    out=[]
    for k,s in data.items():
        assert s.dropna().gt(0).all()
        high=s.gt(640)
        # The latest observed hour and all 12 hourly targets must be available.
        issue=s.notna().rolling(13).sum().eq(13).shift(-11,fill_value=False)
        for y in range(2017,2021):
            a=pd.Timestamp(y,4,1)
            b=pd.Timestamp(y+1,4,1)-pd.Timedelta(hours=1)
            obs=s.loc[a:b]
            ok=issue.loc[a:b].copy()
            ok.iloc[-11:]=False
            # A target hour is represented when at least one admissible origin spans that hour.
            supported=ok.rolling(12,min_periods=1).sum().gt(0)
            raised=obs.gt(640)
            standalone=raised&~raised.shift(1,fill_value=False)
            boundary=int(y>2017 and raised.iloc[0] and high.loc[a-pd.Timedelta(hours=1)])
            exposed=raised&supported
            start=exposed&~exposed.shift(1,fill_value=False)
            prior=obs.shift(1).where(supported.shift(1,fill_value=False))
            prior=prior.fillna(s.shift(1).loc[a:b].where(ok))
            known=start&prior.le(640)
            at_h12=ok.shift(11,fill_value=False)
            quiet=high.shift(1).rolling(12).sum().eq(0).loc[a:b]
            qualified=known&at_h12&quiet
            out.append(dict(station=k[:-3],fold=f'y{y}',runs_continuous_period=int(standalone.sum())-boundary,
                            split_at_year_boundary=boundary,runs_yearwise=int(standalone.sum()),runs_in_forecast_targets=int(start.sum()),
                            left_censored_runs=int((start&~known).sum()),identified_onsets=int(known.sum()),
                            no_eligible_h12_issue=int((known&~at_h12).sum()),
                            earlier_exceedance_in_current_or_first_11=int((known&at_h12&~quiet).sum()),
                            eligible_h12_onsets=int(qualified.sum())))
    d=pd.DataFrame(out)
    assert (d.identified_onsets==d.eligible_h12_onsets+d.no_eligible_h12_issue+d.earlier_exceedance_in_current_or_first_11).all()
    print(d.sum(numeric_only=True))
    args.dest.mkdir(parents=True,exist_ok=True)
    d.to_csv(args.dest/'Onset_counts.csv',index=False,lineterminator='\n')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    for label in ['features','dest']:p.add_argument(label,type=Path)
    run(p.parse_args())

