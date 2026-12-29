"""Well identity, second revision. A dry-only and a wet-only record are the same well
when they sit at the same recorded position (<50 m) and their depths agree within 5 m.
Resolves the five truncated CDUM2LW- records and identifiers spelled differently
between campaigns. Overwrites r01c_station_wellkey.csv, the key every r-script reads."""
import os
from pathlib import Path
import pandas as pd, numpy as np, re
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=f"{R}/revision_r3/output"
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv")
d['sid']=d['Sample ID'].astype(str).str.strip(); tr=d.sid.str.endswith('-')
d['well']=np.where(tr,d.sid+'@'+d.Latitude.astype(str),d.sid)
s=d.groupby('well').Season.agg(lambda x:tuple(sorted(set(x)))); D=d[d.well.map(s)==('Dry',)]; W=d[d.well.map(s)==('Wet',)]
out=[]; P=lambda *a:(out.append(" ".join(map(str,a))),print(*a))
P(f"by identifier: both {(s==('Dry','Wet')).sum()} dry-only {len(D)} wet-only {len(W)} (of which truncated {tr.sum()})")
used=set(); rows=[]
for i,r in W.iterrows():
    c=D[~D.index.isin(used)].copy(); c['m']=np.hypot((c.Latitude-r.Latitude)*111000,(c.Longitude-r.Longitude)*102000); c['dz']=(c.Depth-r.Depth).abs()
    c=c[(c.m<50)&(c.dz<=5)].sort_values(['dz','m'])
    if len(c): j=c.index[0]; used.add(j); rows.append(dict(wet_id=r.sid,dry_id=d.sid[j],district=r.District,depth_wet=r.Depth,depth_dry=d.Depth[j],offset_m=round(c.m.iloc[0],1),candidates=len(c))); d.loc[i,'well']=d.well[j]
m=pd.DataFrame(rows); m.to_csv(f"{O}/s01_matched_pairs.csv",index=False); P(m.to_string())
s=d.groupby('well').Season.agg(lambda x:tuple(sorted(set(x)))); n=s.value_counts()
P(f"after matching: both {n[('Dry','Wet')]} dry-only {n[('Dry',)]} wet-only {n[('Wet',)]} total {len(s)}; max records per well {d.groupby('well').size().max()}")
P("still single, dry:",d[d.well.map(s)==('Dry',)][['sid','District','Depth']].values.tolist()); P("still single, wet:",d[d.well.map(s)==('Wet',)][['sid','District','Depth']].values.tolist())
ok=d[(d.pH<14)&(d.DO<25)]; w=ok.groupby('well').As.median(); P(f"wells after dropping the two impossible records {len(w)}, median As >10: {100*(w>10).mean():.1f}%")
single=d[d.well.map(s).map(len)==1]; pd_=d[d.well.map(s).map(len)==2]
for se in ('Dry','Wet'): P(se,f"single >10 {100*(single[single.Season==se].As>10).mean():.1f}% (n={(single.Season==se).sum()}) paired {100*(pd_[pd_.Season==se].As>10).mean():.1f}%")
p=d.pivot_table(index='well',columns='Season',values=['Depth','Latitude','Longitude'],aggfunc='first').dropna()
dz=(p['Depth','Dry']-p['Depth','Wet']).abs(); km=np.hypot((p['Latitude','Dry']-p['Latitude','Wet'])*111,(p['Longitude','Dry']-p['Longitude','Wet'])*102)
P(f"paired depth >5 m {(dz>5).sum()}, coords >1 km {(km>1).sum()}, either {((dz>5)|(km>1)).sum()}, both {((dz>5)&(km>1)).sum()}")
b=p[(dz>5)|(km>1)].copy(); 
def digitlike(a,b): # one coordinate differs, other identical
    return abs(a-b)<1e-4
P("coordinate disagreements: only lat differs",((km>1)&((p['Longitude','Dry']-p['Longitude','Wet']).abs()<1e-3)).sum(),"only lon",((km>1)&((p['Latitude','Dry']-p['Latitude','Wet']).abs()<1e-3)).sum(),"both",((km>1)&((p['Longitude','Dry']-p['Longitude','Wet']).abs()>=1e-3)&((p['Latitude','Dry']-p['Latitude','Wet']).abs()>=1e-3)).sum(),"km quantiles",km[km>1].quantile([.25,.5,.75,1]).round(1).tolist())
P("depth disagreements at nested (PZ) sites",dz[dz>5].index.str.contains('PZ').sum(),"line wells",dz[dz>5].index.str.contains('LW').sum(),"of",(dz>5).sum())
d[['well']].to_csv(f"{O}/r01c_station_wellkey.csv",index=False); open(f"{O}/s01_summary.txt","w").write("\n".join(out))
