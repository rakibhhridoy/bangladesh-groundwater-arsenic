"""Second revision: a single five-fold partition gives unstable within-class R2, so the
gradient-boosted model is cross-validated over 10 random partitions. Folds hold out whole
wells or whole one-degree blocks. Also the SHAP shares of the full-sample model."""
import os
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
import numpy as np, pandas as pd, shap
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=str(Path(__file__).resolve().parents[1]/"output")
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv"); d['well']=pd.read_csv(f"{O}/r01c_station_wellkey.csv").well.values
d=d[(d.pH<14)&(d.DO<25)&(d.ORP>-1000)].reset_index(drop=True)
F=['PO43-','Fe2+','pH','HCO3-','DO','Mn2+','Ca2+','Na+','Cl-','SO42-','ORP','EC','TDS','Temperature']
X=d[F].values; y=np.log1p(d.As.values); C=['<30','30-80','80-150','>150']; dc=pd.cut(d.Depth,[0,30,80,150,1e4],right=False,labels=C).values
G={'random':np.arange(len(d)),'well':pd.factorize(d.well)[0],'block':pd.factorize(np.floor(d.Latitude).astype(int).astype(str)+'_'+np.floor(d.Longitude).astype(int).astype(str))[0]}
mk=lambda: GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=5,random_state=42,validation_fraction=0.2,n_iter_no_change=50)
def one(rows,g,seed):
    u=np.unique(g[rows]); f=dict(zip(np.random.default_rng(seed).permutation(u),np.arange(len(u))%5)); k=np.array([f[v] for v in g[rows]]); p=np.zeros(len(rows))
    for i in range(5): p[k==i]=mk().fit(X[rows][k!=i],y[rows][k!=i]).predict(X[rows][k==i])
    return p
allr=np.arange(len(d)); jobs=[(s,None,r) for s in G for r in range(10)]+[('well',c,r) for c in C for r in range(10)]
res=Parallel(n_jobs=4)(delayed(one)(allr if c is None else np.flatnonzero(dc==c),G[s],r) for s,c,r in jobs)
out=[f"n={len(d)} wells={d.well.nunique()} blocks={len(np.unique(G['block']))}, 10 random partitions, mean (range) of R2"]; rows=[]
fm=lambda v:f"{np.mean(v):.3f} ({min(v):.3f} to {max(v):.3f})"
for s in G:
    p=[a for a,j in zip(res,jobs) if j[0]==s and j[1] is None]; r={'scheme':s,'all':[r2_score(y,a) for a in p]}
    for c in C: r[c]=[r2_score(y[dc==c],a[dc==c]) for a in p]
    out.append(f"{s:7s} "+" | ".join(f"{k} {fm(r[k])}" for k in ['all']+C)); rows+=[dict(scheme=s,group=k,mean=np.mean(r[k]),lo=min(r[k]),hi=max(r[k])) for k in ['all']+C]
for c in C:
    v=[r2_score(y[dc==c],a) for a,j in zip(res,jobs) if j[1]==c]; out.append(f"within-class model {c} {fm(v)}"); rows.append(dict(scheme='within',group=c,mean=np.mean(v),lo=min(v),hi=max(v)))
sv=np.abs(shap.TreeExplainer(mk().fit(X,y)).shap_values(X)).mean(0); out.append("SHAP % "+", ".join(f"{F[i]} {100*sv[i]/sv.sum():.1f}" for i in (-sv).argsort()))
pd.DataFrame(rows).to_csv(f"{O}/s05_repeated_cv.csv",index=False); open(f"{O}/s05_summary.txt","w").write("\n".join(out)+"\n"); print("\n".join(out))
