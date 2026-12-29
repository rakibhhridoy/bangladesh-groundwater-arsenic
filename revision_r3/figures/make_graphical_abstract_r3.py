"""Graphical abstract: A choropleth of exceedance by mapped deposit unit,
B spoke-and-wheel of the same ranking, C the land-use control.
No panel titles beyond the short labels; palette is the dataviz reference instance."""
import os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats

R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2]))
SP=f"{R}/data/raw/usgs_ofr97470h"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"svg.fonttype":"none","pdf.fonttype":42})
INK,MUT="#0b0b0b","#52514e"
# HOL deep, MID mid, PLEIS pale: dark is always high arsenic
C_HOL,C_PLEIS,C_MID,PANEL="#b3261e","#fbd5bd","#f2946a","#faf3ef"
RAMP=["#fdece0","#fbd5bd","#f8b894","#f2946a","#eb6834","#d9482c","#b3261e","#7d1a15"]
cmap=LinearSegmentedColormap.from_list("as",RAMP)

LAB={'dsd':'Deltaic sand','ac':'Chandina alluv.','dsl':'Deltaic silt','ppc':'Marsh clay/peat',
 'dt':'Tidal deltaic','asl':'Alluvial silt','asc':'Alluv. silt+clay','asd':'Alluvial sand',
 'afy':'Young gravel','de':'Estuarine','dm':'Tidal mud','ava':'Valley alluv.',
 'afo':'Old gravel','csd':'Beach/dune','rb':'Barind resid.','rm':'Madhupur resid.','QTdd':'Dihing/Dupi Tila'}
HOL={'dsd','ac','dsl','ppc','dt'}; OLD={'afo','rb','rm','QTdd'}

g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv")
g=g[g.GLG.isin(LAB)].copy()
st=g.groupby('GLG').agg(n=('As','size'),pct=('As',lambda s:100*(s>10).mean()),
                        po4=('PO43-','median'))
st=st[st.n>=15].sort_values('pct',ascending=False)

fig=plt.figure(figsize=(7.4,4.75),dpi=300); fig.patch.set_facecolor("white")
HDR=0.949          # one baseline for all three panel headers

def header(x,tag,sub):
    fig.text(x,HDR,tag,fontsize=11,fontweight="bold",color=INK,va="center")
    fig.text(x+0.022,HDR,sub,fontsize=7.6,color=MUT,va="center")

# ================= A: choropleth by deposit unit =================
axA=fig.add_axes([0.008,0.177,0.250,0.723]); axA.axis("off")
geo=gpd.read_file(f"{SP}/geo8bg.shp").set_crs("EPSG:4326",allow_override=True)
bgd=gpd.read_file(f"{R}/data/raw/shapefiles/bangladesh.geojson")
geo=geo[geo.GLG.isin(st.index)].copy()
geo['pct']=geo.GLG.map(st.pct)
geo=gpd.clip(geo,bgd)
LEV=[0,5,15,30,45,60,75]
norm=BoundaryNorm(LEV,cmap.N)
geo.plot(ax=axA,column='pct',cmap=cmap,norm=norm,edgecolor="white",linewidth=0.15,zorder=2)
bgd.boundary.plot(ax=axA,color=INK,lw=0.7,zorder=3)
header(0.020,"A","WHO exceedance by deposit unit")
cax=fig.add_axes([0.030,0.123,0.200,0.020])
cb=fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=norm),cax=cax,
                ticks=LEV,orientation="horizontal")
cb.ax.set_xticklabels([str(v) for v in LEV],fontsize=6.6,color=MUT)
cb.set_label("samples above WHO 10 µg/L (%)",fontsize=7.0,color=MUT,labelpad=2)
cb.outline.set_visible(False); cb.ax.tick_params(length=2,color=MUT)

# ================= B: the joint partition =================
# One point per deposit unit. Arsenic exceedance against median phosphate shows
# that the two solutes divide on the same boundary, which is the paper's claim.
axB=fig.add_axes([0.335,0.161,0.355,0.695]); axB.set_facecolor("white")
codes=list(st.index); px=st.po4.values; py=st.pct.values; pn=st.n.values
cols=[C_HOL if c in HOL else C_PLEIS if c in OLD else C_MID for c in codes]
axB.scatter(px,py,s=26+3.2*np.sqrt(pn)*2.4,c=cols,zorder=3,
            edgecolors=INK,linewidths=0.5,alpha=0.95)
rho,pv=stats.spearmanr(px,py)
b,a=np.polyfit(np.log10(px),py,1)
xs=np.linspace(px.min()*0.9,px.max()*1.08,50)
axB.plot(xs,a+b*np.log10(xs),color="#6f6e6a",lw=1.0,ls="--",zorder=2)
axB.axhline(0,color="#e6e5e1",lw=0.6,zorder=1)

# label the units that carry the argument; the grey middle stays unlabelled
PLACE={'dsd':(7,3,'left'),'ac':(7,2,'left'),'dsl':(-7,2,'right'),'ppc':(7,1,'left'),
       'dt':(0,-11,'center'),'rb':(14,9,'center'),'afo':(0,10,'center'),
       'rm':(0,-11,'center'),'QTdd':(9,1,'left')}
for c,x,y in zip(codes,px,py):
    if c not in PLACE: continue
    dx,dy,ha=PLACE[c]
    axB.annotate(LAB[c],(x,y),textcoords="offset points",xytext=(dx,dy),
                 ha=ha,va="center",fontsize=6.1,color=INK,zorder=5)

axB.set_xscale("log")
axB.set_xticks([0.4,0.6,1.0,1.5,2.0]); axB.set_xticklabels(["0.4","0.6","1.0","1.5","2.0"],fontsize=6.8)
axB.set_xlim(0.31,2.55); axB.set_ylim(-13,86)
axB.set_yticks([0,20,40,60,80]); axB.set_yticklabels(["0","20","40","60","80%"],fontsize=6.8)
axB.set_xlabel("median phosphate (mg/L), log scale",fontsize=7.2,color=MUT)
axB.set_ylabel("samples above WHO 10 µg/L (%)",fontsize=7.2,color=MUT)
axB.tick_params(length=2,color=MUT,labelcolor=MUT)
for sp in ("top","right"): axB.spines[sp].set_visible(False)
for sp in ("left","bottom"): axB.spines[sp].set_color("#c9c8c2"); axB.spines[sp].set_linewidth(0.6)
axB.grid(axis="y",color="#f0efec",lw=0.5,zorder=0); axB.set_axisbelow(True)
axB.text(0.03,0.985,"one point per mapped deposit unit,\narea increasing with sample count",
         transform=axB.transAxes,ha="left",va="top",fontsize=6.1,color=MUT,linespacing=1.35)
axB.text(0.03,0.855,f"Spearman $\\rho$ = {rho:.2f},  p = {pv:.3f}",transform=axB.transAxes,
         ha="left",va="top",fontsize=6.6,color=INK)
header(0.332,"B","arsenic and phosphate divide together")

fig.legend(handles=[Patch(facecolor=C_HOL,label="Holocene deltaic"),
                    Patch(facecolor=C_MID,label="alluvial, estuarine, coastal"),
                    Patch(facecolor=C_PLEIS,label="Pleistocene terrace + older")],
           frameon=False,fontsize=7.0,loc="center",bbox_to_anchor=(0.505,0.042),
           ncol=3,handlelength=1.0,handleheight=0.9,columnspacing=1.5)

# ================= C: land-use control =================
axC=fig.add_axes([0.780,0.265,0.185,0.569]); axC.set_facecolor(PANEL)
xc=np.arange(2); po=[1.260,0.442]
axC.bar(xc,po,0.44,color=[C_HOL,C_PLEIS],zorder=3,edgecolor=INK,linewidth=0.5,
        hatch="///")
for xi,v in zip(xc,po):
    axC.text(xi,v+0.05,f"{v:.2f}",ha="center",fontsize=7.6,color=INK,fontweight="bold")
axC.set_xticks(xc); axC.set_xticklabels(["Holocene\ndeltaic","Pleistocene\nterrace"],fontsize=7.0)
axC.set_ylim(0,1.62); axC.set_yticks([]); axC.set_xlim(-0.62,1.62)
for sp in ("top","right","left"): axC.spines[sp].set_visible(False)
axC.tick_params(axis="y",length=0); axC.tick_params(labelsize=7.0,color=MUT)
header(0.782,"C","cropland wells only")
fig.text(0.872,0.172,"phosphate (mg/L)\nsame land use, different sediment\n$p < 10^{-11}$",
         ha="center",va="top",fontsize=6.6,color=MUT,linespacing=1.5)

o=f"{R}/revision_r3/output/Graphical_Abstract"
for e in ("pdf","png","svg"):
    fig.savefig(f"{o}.{e}",facecolor="white",dpi=600 if e=="png" else None)
print("  wrote Graphical_Abstract .pdf .png .svg")
