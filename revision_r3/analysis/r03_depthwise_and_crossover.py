"""Partial correlations of arsenic with phosphate and iron by physiographic unit, wells
shallower and deeper than 80 m (Supplementary Table S10). The depth-class correlations
of the first revision script are now in s06, and the survey comparison in s08."""
import os
from pathlib import Path
import pandas as pd, numpy as np, sys
from scipy import stats
from scipy.stats import rankdata
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=f"{R}/revision_r3/output"
HOL={'dsd','ac','dsl','ppc','dt'}; OLD={'afo','rb','rm','QTdd'}
out=[]; P=lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a, flush=True))
g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv")
full=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv")
full['well']=pd.read_csv(f"{O}/r01c_station_wellkey.csv").well.values
g=g.merge(full[['Sample ID','Season','Depth','Latitude','Longitude','well']],on=['Sample ID','Season','Depth','Latitude','Longitude'])
g=g[g.As.notna()&g.Depth.notna()&g['PO43-'].notna()&g['Fe2+'].notna()].copy()
g['lAs']=np.log10(g.As.clip(lower=0.1)); g['PO4']=g['PO43-']; g['Fe']=g['Fe2+']
g['age']=np.where(g.GLG.isin(HOL),'Holocene',np.where(g.GLG.isin(OLD),'Pleistocene','other'))

def prho(d,x,z,y='lAs'):
    """partial Spearman of y with x controlling list z (rank residualisation)"""
    C=np.c_[np.ones(len(d)),*[rankdata(d[c]) for c in z]] if z else np.ones((len(d),1))
    r=lambda v: v-C@np.linalg.lstsq(C,v,rcond=None)[0]
    return np.corrcoef(r(rankdata(d[y])),r(rankdata(d[x])))[0,1]
def boot(d,fn,B=1000,seed=42):
    rng=np.random.default_rng(seed); grp=[v for _,v in d.groupby('well')]; n=len(grp); vals=[]
    for _ in range(B):
        s=pd.concat([grp[i] for i in rng.integers(0,n,n)]); vals.append(fn(s))
    return np.nanpercentile(vals,[2.5,97.5])
def row(d,lab):
    rp=stats.spearmanr(d.As,d.PO4); rf=stats.spearmanr(d.As,d.Fe)
    pp=prho(d,'PO4',['Fe']); pf=prho(d,'Fe',['PO4'])
    cp=boot(d,lambda s:stats.spearmanr(s.As,s.PO4)[0]); cpp=boot(d,lambda s:prho(s,'PO4',['Fe']))
    cf=boot(d,lambda s:stats.spearmanr(s.As,s.Fe)[0])
    P(f"  {lab:24s} n={len(d):4d} wells={d.well.nunique():4d} | As-PO4 rho={rp[0]:+.3f} [{cp[0]:+.2f},{cp[1]:+.2f}] p={rp[1]:.1g} | As-PO4|Fe {pp:+.3f} [{cpp[0]:+.2f},{cpp[1]:+.2f}]"
      f" | As-Fe rho={rf[0]:+.3f} [{cf[0]:+.2f},{cf[1]:+.2f}] | As-Fe|PO4 {pf:+.3f}")
    return dict(group=lab,n=len(d),wells=d.well.nunique(),rho_PO4=rp[0],lo_PO4=cp[0],hi_PO4=cp[1],p_PO4=rp[1],prho_PO4_Fe=pp,plo=cpp[0],phi=cpp[1],rho_Fe=rf[0],lo_Fe=cf[0],hi_Fe=cf[1],prho_Fe_PO4=pf)
P("[E] physiographic zone: As-PO4|Fe and As-Fe|PO4, shallow (<80 m) vs deep (>=80 m)")
zt=[]
for z,s in g.groupby('physio'):
    a=s[s.Depth<80]; b=s[s.Depth>=80]
    if len(a)>=20 and len(b)>=20:
        r=(prho(a,'PO4',['Fe']),prho(a,'Fe',['PO4']),prho(b,'PO4',['Fe']),prho(b,'Fe',['PO4']))
        lead_s='PO4' if r[0]>r[1] else 'Fe'; lead_d='PO4' if r[2]>r[3] else 'Fe'
        P(f"  {z:28s} <80m n={len(a):3d} PO4 {r[0]:+.2f} Fe {r[1]:+.2f} ({lead_s}) | >=80m n={len(b):3d} PO4 {r[2]:+.2f} Fe {r[3]:+.2f} ({lead_d})  shift={'yes' if (lead_s,lead_d)==('PO4','Fe') else 'no'}")
        zt.append(dict(zone=z,n_sh=len(a),n_dp=len(b),po4_sh=r[0],fe_sh=r[1],po4_dp=r[2],fe_dp=r[3]))
    else: P(f"  {z:28s} insufficient (n<80m={len(a)}, n>=80m={len(b)})")
pd.DataFrame(zt).to_csv(f"{O}/r03_zones.csv",index=False)
open(f"{O}/r03_summary.txt","w").write("\n".join(out))
