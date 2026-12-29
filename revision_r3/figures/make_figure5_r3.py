"""Figure 5, second revision: phosphate surface (panel D) from medians per well on the
corrected well key; until R1 it grouped on exact coordinates."""
import os
from pathlib import Path
import sys, pathlib
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); sys.path.insert(0,f"{R}/revision_r2/figures/lib")
import make_figures_hq as M, figstyle as fs, pandas as pd
src=open(f"{R}/revision_r2/figures/lib/make_figures_hq.py").read(); code=src[src.index("def fig_h1():"):]; code=code[:code.index("\n# ====",50)]
def rep(a,b):
    global code; assert code.count(a)==1,(a,code.count(a)); code=code.replace(a,b)
rep("""wp = (df[(df['PO43-'] > 0)].groupby(['Longitude', 'Latitude'])['PO43-']
            .median().reset_index())
    wp.columns = ['lon', 'lat', 'po4']""","""wp = df[(df['PO43-'] > 0) & (df.pH < 14) & (df.DO < 25)].groupby('well').agg(lon=('Longitude','first'),lat=('Latitude','first'),po4=('PO43-','median')).reset_index(); print('wells in panel D', len(wp))""")
# panel B: the three leading ions in the warm ramp, all others grey
rep("[fs.PO4 if c=='PO43-' else fs.HCO3 if c=='HCO3-' else fs.FE if c=='Fe2+' else fs.MUTE for c in rho]","[{'PO43-':'#b3261e','HCO3-':'#eb6834','Fe2+':'#f8b894'}.get(c,fs.MUTE) for c in rho]")
df=M.df.copy(); df['well']=pd.read_csv(f"{R}/revision_r3/output/r01c_station_wellkey.csv").well.values
ns={**M.__dict__,'df':df,'__file__':f"{R}/revision_r3/run_all.sh"}; exec(code,ns)
print(fs.save_all(ns['fig_h1'](),'H1_combined_figure',pathlib.Path(f"{R}/revision_r3/output")))
