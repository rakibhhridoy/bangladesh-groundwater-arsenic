"""Second revision: correlations with arsenic with each well counted once (median record).
Intervals resample 0.5-degree blocks, so neighbouring wells stay together."""
import os
from pathlib import Path
import os,numpy as np,pandas as pd
from scipy.stats import rankdata
A=str(Path(__file__).resolve().parents[1]/"output")
d=pd.read_csv(f"{A}/../../data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv"); d['well']=pd.read_csv(f"{A}/r01c_station_wellkey.csv").well.values
d=d[(d.pH<14)&(d.DO<25)&(d.ORP>-1000)&d.Latitude.between(20,27)&d.Longitude.between(88,93)]
C=['PO43-','HCO3-','Fe2+','ORP']; w=d.groupby('well')[['As','Depth','Latitude','Longitude']+C].median()
f=lambda m:np.corrcoef(np.apply_along_axis(rankdata,0,m),rowvar=False)[0,1:]
rows=[]
for lab,a,b in [('All wells',0,1e4),('<30',0,30),('30-80',30,80),('80-150',80,150),('>=150',150,1e4)]:
    s=w[(w.Depth>=a)&(w.Depth<b)]; k=(np.floor(s.Latitude*2)*1000+np.floor(s.Longitude*2)).values; ix=[np.flatnonzero(k==u) for u in np.unique(k)]
    M=s[['As']+C].values; rng=np.random.default_rng(42); r=f(M); q=np.array([f(M[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])]) for _ in range(2000)])
    o=dict(group=lab,n=len(s),blocks=len(ix))
    for j,c in enumerate(C):
        o[c],o[c+'_lo'],o[c+'_hi']=r[j],*np.percentile(q[:,j],[2.5,97.5])
        if j: o['diff_'+c+'_lo'],o['diff_'+c+'_hi']=np.percentile(np.abs(q[:,0])-np.abs(q[:,j]),[2.5,97.5])
    rows.append(o)
t=pd.DataFrame(rows); t.to_csv(f"{A}/s07_well_correlations.csv",index=False); open(f"{A}/s07_summary.txt","w").write(t.round(3).T.to_string()); print(t.round(3).T.to_string())
