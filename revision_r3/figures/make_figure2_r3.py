"""New figure: WHO exceedance by mapped deposit type with bootstrap 95% CIs,
and the depth-versus-deposit discrimination comparison. No figure title."""
import os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np, pandas as pd
from scipy import stats

R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2]))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"svg.fonttype":"none","pdf.fonttype":42})
INK,MUT="#0b0b0b","#52514e"
# HOL deep, MID mid, PLEIS pale: dark is always high arsenic
C_HOL,C_PLEIS,C_MID="#b3261e","#fbd5bd","#f2946a"

LAB={'dsd':'Deltaic sand','ac':'Chandina alluvium','dsl':'Deltaic silt','ppc':'Marsh clay and peat',
 'dt':'Tidal deltaic','asl':'Alluvial silt','asc':'Alluvial silt + clay','asd':'Alluvial sand',
 'afy':'Young gravelly sand','de':'Estuarine','dm':'Tidal mud','ava':'Valley alluvium',
 'afo':'Old gravelly sand','csd':'Beach / dune sand','rb':'Barind residuum',
 'rm':'Madhupur residuum','QTdd':'Dihing / Dupi Tila'}
HOL={'dsd','ac','dsl','ppc','dt'}; OLD={'afo','rb','rm','QTdd'}

g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv")
_d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv"); _d['well']=pd.read_csv(f"{R}/revision_r3/output/r01c_station_wellkey.csv").well.values
_k=['Sample ID','Season','Depth','Latitude','Longitude']; g=g.merge(_d[_k+['well']],on=_k,how='left'); assert g.well.notna().all()
def wboot(sub,B=2000):
    """percentage above 10 with a 95% interval from resampling whole wells"""
    w=sub.assign(e=sub.As>10).groupby('well').e.agg(['sum','size']).values; ix=rng.integers(0,len(w),(B,len(w)))
    return np.percentile(100*w[ix,0].sum(1)/w[ix,1].sum(1),[2.5,97.5])
g=g[g.GLG.isin(LAB)].copy()
cond=[(g.Depth>=0)&(g.Depth<30),(g.Depth>=30)&(g.Depth<80),(g.Depth>=80)&(g.Depth<150),(g.Depth>=150)]
g['dclass']=np.select(cond,['Shallow\n<30 m','Intermediate\n30–80 m','Medium-Deep\n80–150 m','Deep\n≥150 m'],default='Deep\n≥150 m')

rng=np.random.default_rng(42)
rows=[]
for k,sub in g.groupby('GLG'):
    if len(sub)<15: continue
    a=sub['As'].dropna().values; pct=100*(a>10).mean()
    lo,hi=wboot(sub)
    rows.append(dict(code=k,name=LAB[k],n=len(a),pct=pct,lo=lo,hi=hi))
t=pd.DataFrame(rows).sort_values('pct')
print(f"  units plotted: {len(t)}  n={t.n.sum()}")

fig=plt.figure(figsize=(7.2,5.2),dpi=300); fig.patch.set_facecolor("white")

# ---- A: ranked units with CIs ----
axA=fig.add_axes([0.235,0.115,0.455,0.855])
y=np.arange(len(t))
cols=[C_HOL if c in HOL else C_PLEIS if c in OLD else C_MID for c in t.code]
axA.hlines(y,t.lo,t.hi,color=MUT,lw=1.0,zorder=2)
axA.scatter(t.pct,y,s=46,c=cols,zorder=3,edgecolors=INK,linewidths=0.5)
for yy,r in zip(y,t.itertuples()):
    axA.text(r.hi+1.4,yy,f"{r.pct:.1f}",va="center",fontsize=6.9,color=INK)
    axA.text(114,yy,f"n={r.n}",va="center",ha="right",fontsize=6.2,color=MUT)
axA.set_yticks(y); axA.set_yticklabels(t.name,fontsize=7.4)
axA.set_xlim(-2,116); axA.set_xlabel("samples above WHO 10 µg/L (%), with 95% CI",fontsize=7.8,color=MUT)
axA.grid(axis="x",color="#eceae6",lw=0.5,zorder=0); axA.set_axisbelow(True)
for sp in ("top","right","left"): axA.spines[sp].set_visible(False)
axA.tick_params(axis="y",length=0); axA.tick_params(labelsize=7.4,color=MUT)
axA.legend(handles=[Patch(facecolor=C_HOL,label="Holocene deltaic"),
                    Patch(facecolor=C_MID,label="alluvial, estuarine, coastal"),
                    Patch(facecolor=C_PLEIS,label="Pleistocene terrace + older")],
           frameon=False,fontsize=6.9,loc="center right",bbox_to_anchor=(0.72,0.085),handlelength=1.0,handleheight=0.9,labelspacing=0.35)
axA.text(0.0,-0.075,"A",transform=axA.transAxes,fontsize=11,fontweight="bold",color=INK)

# ---- B: depth-class comparison, same axis scale ----
axB=fig.add_axes([0.845,0.115,0.140,0.855])
dr=[]
for k,sub in g.groupby('dclass'):
    a=sub['As'].dropna().values; pct=100*(a>10).mean()
    lo,hi=wboot(sub); dr.append(dict(name=k,n=len(a),pct=pct,lo=lo,hi=hi))
dd=pd.DataFrame(dr).sort_values('pct')
yb=np.arange(len(dd))
axB.hlines(yb,dd.lo,dd.hi,color=MUT,lw=1.0,zorder=2)
axB.scatter(dd.pct,yb,s=46,c=MUT,zorder=3,edgecolors=INK,linewidths=0.5)
for yy,r in zip(yb,dd.itertuples()): axB.text(r.hi+2.0,yy,f"{r.pct:.1f}",va="center",fontsize=6.9,color=INK)
axB.set_yticks(yb); axB.set_yticklabels(dd.name,fontsize=7.0)
axB.set_xlim(-2,116); axB.set_xlabel("same axis",fontsize=7.8,color=MUT)
axB.grid(axis="x",color="#eceae6",lw=0.5,zorder=0); axB.set_axisbelow(True)
for sp in ("top","right","left"): axB.spines[sp].set_visible(False)
axB.tick_params(axis="y",length=0); axB.tick_params(labelsize=7.4,color=MUT)
axB.text(0.0,-0.075,"B",transform=axB.transAxes,fontsize=11,fontweight="bold",color=INK)

# effect sizes
def eps2(col):
    sub=[x['As'].dropna().values for _,x in g.groupby(col) if len(x)>=15]
    H,_=stats.kruskal(*sub); k=len(sub); N=sum(len(s) for s in sub); return (H-k+1)/(N-k), H
e1,H1=eps2('GLG'); e2,H2=eps2('dclass')
axA.text(22,15.4,f"$\\varepsilon^2$ = {e1:.3f}",ha="center",va="center",fontsize=7.6,color=INK,fontweight="bold")
axB.text(108,1.5,f"$\\varepsilon^2$ = {e2:.3f}",ha="right",va="center",fontsize=7.6,color=INK,fontweight="bold")
print(f"  deposit eps2={e1:.3f} (H={H1:.1f})   depth eps2={e2:.3f} (H={H2:.1f})   ratio={e1/e2:.1f}x")

for e in ("pdf","png"):
    fig.savefig(f"{R}/revision_r3/output/Figure_deposit_ranking.{e}",facecolor="white",
                bbox_inches="tight",dpi=600 if e=="png" else None)
print("  wrote Figure_deposit_ranking .pdf .png")
