"""Second revision: repeated measurements in the pooled regressions (Table 3) and in the
pooled rank tests. Coefficients with errors clustered by well, and the same models on one
median record per well."""
import os
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm, os
from scipy import stats
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=str(Path(__file__).resolve().parents[1]/"output"); out=[]
P=lambda *a:(out.append(" ".join(map(str,a))),print(*a))
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv"); d['well']=pd.read_csv(f"{O}/r01c_station_wellkey.csv").well.values
d.loc[d.pH>14,'pH']=np.nan; d.loc[d.DO>25,'DO']=np.nan
V=['PO43-','Fe2+','pH','HCO3-','DO']
def models(x):
    x=x.copy(); z=lambda s:(s-s.mean())/s.std(); return {'Combined':V,'Phosphate':['PO43-','Fe2+','pH','PxpH'],'Reductive':['Fe2+','HCO3-','FexH'],'pH':['pH','HCO3-']}
for lab,x in [('samples',d),('well medians',d.groupby('well')[['As']+V].median().reset_index())]:
    x=x[x.As<=x.As.quantile(.99)].dropna(subset=V).copy()
    for c in V: x[c]=(x[c]-x[c].mean())/x[c].std()
    x['PxpH']=x['PO43-']*x.pH; x['FexH']=x['Fe2+']*x['HCO3-']
    for m,c in models(x).items():
        f=sm.OLS(x.As,sm.add_constant(x[c])); r=f.fit() if lab!='samples' else f.fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(x.well)[0]})
        ci=r.conf_int(); P(f"{lab:13s} {m:10s} n={len(x)} R2={r.rsquared:.3f} AIC={f.fit().aic:.1f} | "+"; ".join(f"{k} {r.params[k]:+.1f} [{ci.loc[k,0]:.1f}, {ci.loc[k,1]:.1f}]" for k in c))
rng=np.random.default_rng(42); ix=[np.flatnonzero(d.well.values==w) for w in d.well.unique()]
for c in ['PO43-','HCO3-','Fe2+','ORP']:
    x=d[c].where(~((d.ORP<-1000)&(c=='ORP'))).values; a=d.As.values; b=[]
    for _ in range(1000):
        s=np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))]); m=~np.isnan(x[s]); b.append(stats.spearmanr(a[s][m],x[s][m])[0])
    m=~np.isnan(x); P(f"rho As-{c} {stats.spearmanr(a[m],x[m])[0]:.3f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}] | well medians {stats.spearmanr(*d.assign(v=x).groupby('well')[['As','v']].median().dropna().values.T)[0]:.3f}")
open(f"{O}/s04_summary.txt","w").write("\n".join(out)+"\n")
