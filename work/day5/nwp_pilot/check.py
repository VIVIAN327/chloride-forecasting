"""Independent joins on S3 object lists, time intervals, grid sharing and decoded forecasts."""
from timestamps import *
import collections
def main():
    a=read(O/'Pilot_origins.csv');t=read(O/'S3_object_times.csv')
    d=read(O/'Daily_12h.csv');m=read(O/'GRIB_ranges.csv')
    assert len(a)==471 and len(d)==672 and len(m)==273
    lookup={(r['cycle_utc'],int(r['lead_h'])):r for r in t}
    for r in a:
        c=parse(r['cycle_utc']);issue=parse(r['issue_utc']);f=int(r['age_h'])
        assert issue==c+f*H and int(r['min_age_h'])<=f<=24 and int(r['common'])==1
        assert (issue-5*H).replace(tzinfo=None).isoformat()==r['issue_EST']
        assert issue+12*H<=parse('2021-04-01T05:00:00Z')
        files=[lookup[r['cycle_utc'],step] for step in range(f,f+13)]
        q=max(parse(x[key]) for x in files for key in ('last_modified_utc','index_last_modified_utc'))+H/4
        assert q<=issue and stamp(q)==r['proxy_ready_utc']
    subset={x['issue_utc']:x for x in a if x['min_age_h']=='6'}
    assert len(subset)==157
    unique={};g=collections.defaultdict(set);s=collections.defaultdict(set)
    for row in d:
        c=row['cycle_utc'];t0=row['issue_utc'];u=parse(t0);h=int(row['h'])
        assert subset[t0]['cycle_utc']==c and subset[t0]['proxy_ready_utc']==row['proxy_ready_utc']
        assert parse(c)+int(row['forecast_step_h'])*H==parse(row['valid_utc'])==u+h*H
        assert row['negative_increment']=='0' and float(row['total_precip_mm_raw_diff'])>=-1e-6
        key=(t0,row['grid_lat'],row['grid_lon'],h)
        vals=(row['T2m_C_end'],row['total_precip_mm_raw_diff'])
        assert unique.setdefault(key,vals)==vals
        g[t0,row['station']].add(h)
        s[t0].add(key[1:3])
    assert len(g)==7*8 and all(v==set(range(1,13)) for v in g.values())
    assert len(s)==7 and all(v for v in s.values())
    assert len(unique)==sum(len(v) for v in s.values())*12
    for x in m:assert hashlib.sha256((C/x['file']).read_bytes()).hexdigest()==x['sha256']
    rates=collections.Counter(int(x['age_h']) for x in subset.values())
    flags=collections.Counter(float(row['total_precip_mm_raw_diff'])>0 for row in d)
    summary=dict(status='PASS',matched_issue_times=len(subset),decoded_issue_times=len(s),verified_station_leads=len(d),distinct_grid_leads=len(unique),
         age_hours_count=dict(rates),verified_file_ranges=sum(bool(x['range']) for x in m),verified_indexes=sum(not x['range'] for x in m),
         records_with_positive_precip=flags[True],negative_increments=0,maximum_1h_precip_mm=max(float(row['total_precip_mm_raw_diff']) for row in d),
         bytes_sampled=sum(int(x['size']) for x in m),
         limitation='S3 LastModified is a screening proxy, not the historical first-publication timestamp. An unverified cycle is not proof of absence.')
    (O/'QA.json').write_text(json.dumps(summary,indent=2),'utf8')
    print(summary)
if __name__=='__main__':main()

