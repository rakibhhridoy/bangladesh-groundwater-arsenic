"""Second revision: sections A to D of r03 (depth-class correlations with whole-well
bootstrap intervals) on the corrected well key, with array resampling instead of
DataFrame concatenation. Same resampling scheme and seed as r03."""
import os
from pathlib import Path
import os, re, numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
O=str(Path(__file__).resolve().parents[1]/"output"); src=open(Path(__file__).with_name("r03_depthwise_and_crossover.py")).read()
ns={'__file__':str(Path(__file__).with_name('r03_depthwise_and_crossover.py'))}; exec(src[:src.index("def prho(")],ns); g=ns['g']
def rk(a): return rankdata(a,axis=0)
def stat(M):
    R=np.corrcoef(rk(M),rowvar=False); a,b,c=R[0,1],R[0,2],R[1,2]
    return R[3,1],(a-b*c)/np.sqrt((1-b*b)*(1-c*c)),R[3,2],(b-a*c)/np.sqrt((1-a*a)*(1-c*c))
rows=[]
def row(d,lab):
    M=np.c_[d.lAs,d.PO4,d.Fe,d.As]; w=d.well.values; ix=[np.flatnonzero(w==u) for u in np.unique(w)]; n=len(ix); rng=np.random.default_rng(42); B=[]
    for _ in range(1000): B.append(stat(M[np.concatenate([ix[i] for i in rng.integers(0,n,n)])]))
    lo,hi=np.nanpercentile(B,[2.5,97.5],axis=0); s=stat(M); r=spearmanr(d.As,d.PO4)
    rows.append(dict(group=lab,n=len(d),wells=n,rho_PO4=r[0],lo_PO4=lo[0],hi_PO4=hi[0],p_PO4=r[1],prho_PO4_Fe=s[1],plo=lo[1],phi=hi[1],rho_Fe=spearmanr(d.As,d.Fe)[0],lo_Fe=lo[2],hi_Fe=hi[2],prho_Fe_PO4=s[3],flo=lo[3],fhi=hi[3]))
labs=['<30 m','30-80 m','80-150 m','>150 m']; g['dc']=pd.cut(g.Depth,[0,30,80,150,1e4],right=False,labels=labs); row(g,'all')
for k in labs: row(g[g.dc==k],k)
for a in ['Holocene','Pleistocene']:
    for k in labs:
        s=g[(g.dc==k)&(g.age==a)]
        if len(s)>=25: row(s,f"{a} {k}")
for name,b,l in [('DPHE shallow/deep at 150 m',[0,150,1e4],['<150','>150']),('three-tier 50/150 m',[0,50,150,1e4],['<50','50-150','>150']),('quartiles',None,['Q1','Q2','Q3','Q4'])]:
    g['alt']=pd.qcut(g.Depth.rank(method='first'),4,labels=l) if b is None else pd.cut(g.Depth,b,right=False,labels=l)
    for k in l: row(g[g.alt==k],f"{name}: {k}")
t=pd.DataFrame(rows); t.to_csv(f"{O}/r03_depthwise_correlations.csv",index=False)
print(t[['group','n','wells','rho_PO4','lo_PO4','hi_PO4','prho_PO4_Fe','plo','phi','rho_Fe','lo_Fe','hi_Fe','prho_Fe_PO4','flo','fhi']].round(3).to_string())
