"""Figure 4, second revision: >=150 m labels, panel E on mapped physiographic units
(Persits et al. 1997) instead of coordinate rectangles, middle group renamed."""
import os
from pathlib import Path
import sys, pandas as pd, pathlib
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); sys.path.insert(0,f"{R}/revision_r2/figures/lib")
import make_figures_hq as M, figstyle as fs
src=open(f"{R}/revision_r2/figures/lib/make_figures_hq.py").read(); code=src[src.index("def fig_h2():"):src.index("def fig_h2_spline():")]
def rep(a,b):
    global code; assert code.count(a)==1,(a,code.count(a)); code=code.replace(a,b)
rep("'Deep\\n$>$150 m'","'Deep\\n$\\\\geq$150 m'"); rep("30--80 m","30–80 m"); rep("80--150 m","80–150 m")
rep("'alluvial / other'","'alluvial, estuarine, coastal'")
rep("fontsize=8)\n    axD.invert_yaxis()","fontsize=6.4)\n    axD.invert_yaxis()")
g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv"); t=g.groupby('physio').As.agg(As_mean='mean',n='size').reset_index().rename(columns={'physio':'Phys_Zone'})
t=t[t.n>=30].sort_values('As_mean',ascending=False).reset_index(drop=True); t['Phys_Zone']=t.Phys_Zone.str.replace('Flood Plain','Floodplain')
ns={**M.__dict__,'t11':t,'_SRC':f"{R}/revision_r2/figures/lib/make_figures_hq.py",'zlabels':lambda:[a+"\n"+b for a,b in zip(M.ZSHORT,['<30 m','30–80 m','80–150 m','≥150 m'])]}
exec(code,ns); print(fs.save_all(ns['fig_h2'](),'H2_combined_figure',pathlib.Path(f"{R}/revision_r3/output"))); print(t.round(1).to_string())
