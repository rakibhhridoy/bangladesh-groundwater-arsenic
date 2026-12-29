"""Supplementary figures, second revision. Replaces the exploratory plots carried until
R1 (internal titles, an empty panel, impossible field values plotted)."""
import os
from pathlib import Path
import sys, numpy as np, pandas as pd
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=f"{R}/revision_r3/output"; sys.path.insert(0,f"{R}/revision_r2/figures/lib")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import figstyle as fs, statsmodels.api as sm
from scipy import stats
fs.set_style(); INK=fs.INK
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv")
d.loc[d.pH>14,'pH']=np.nan; d.loc[d.DO>25,'DO']=np.nan; d.loc[d.ORP<-1000,'ORP']=np.nan
ION={'PO43-':r'PO$_4^{3-}$','HCO3-':r'HCO$_3^-$','Fe2+':r'Fe$^{2+}$','ORP':'ORP','Mn2+':r'Mn$^{2+}$','SO42-':r'SO$_4^{2-}$','NO3-':r'NO$_3^-$','Cl-':r'Cl$^-$','Ca2+':r'Ca$^{2+}$','Mg2+':r'Mg$^{2+}$','Na+':r'Na$^+$','K+':r'K$^+$','EC':'EC','pH':'pH','DO':'DO','Depth':'Depth'}
CL=[('<30 m',0,30),('30–80 m',30,80),('80–150 m',80,150),('≥150 m',150,1e4)]
def save(f,n): f.savefig(f"{O}/{n}.png",dpi=400,facecolor='white',bbox_inches='tight'); f.savefig(f"{O}/{n}.pdf",facecolor='white',bbox_inches='tight'); plt.close(f)
# CBE
f,a=plt.subplots(figsize=(6.4,3.6)); c=d.CBE_percent; a.hist(c,bins=45,color=fs.BAR,edgecolor=INK,linewidth=0.3,hatch=fs.HATCH_1)
for v,ls in ((5,'--'),(10,':')):
    for s_ in (-v,v): a.axvline(s_,color=INK,ls=ls,lw=1)
a.set_xlabel('charge-balance error (%)'); a.set_ylabel('samples'); save(f,'S_cbe_histogram'); print("CBE",c.median(),c.abs().median(),(c.abs()<=10).mean(),(c.abs()<=5).mean())
# major-ion plot
eq={'Na+':22.99,'K+':39.10,'Ca2+':20.04,'Mg2+':12.153}; an={'HCO3-':61.02,'CO3-':30.0,'Cl-':35.45,'SO42-':48.03}
C=sum(d[k].fillna(0)/v for k,v in eq.items()); A=sum(d[k].fillna(0)/v for k,v in an.items())
x=100*(d['Na+'].fillna(0)/eq['Na+']+d['K+'].fillna(0)/eq['K+'])/C; y=100*(d['HCO3-'].fillna(0)/an['HCO3-']+d['CO3-'].fillna(0)/an['CO3-'])/A
f,a=plt.subplots(figsize=(6.4,4.4)); o=np.argsort(d.As.values); s=a.scatter(x.values[o],y.values[o],c=np.log10(d.As.clip(lower=0.1)).values[o],cmap='YlOrRd',s=11,edgecolors=INK,linewidths=0.15,rasterized=True)
a.axvline(50,color=INK,ls='--',lw=.7); a.axhline(50,color=INK,ls='--',lw=.7); cb=f.colorbar(s,ax=a); cb.set_ticks([-1,0,1,2]); cb.set_ticklabels(['≤0.1','1','10','100']); cb.set_label(r'arsenic ($\mu$g L$^{-1}$)')
a.set_xlabel(r'Na$^+$ + K$^+$ (% of cation equivalents)'); a.set_ylabel(r'HCO$_3^-$ + CO$_3^{2-}$ (% of anion equivalents)'); save(f,'S_major_ions')
q=pd.Series(np.select([(x<50)&(y>=50),(x>=50)&(y>=50),(x>=50)&(y<50)],['Ca-Mg/HCO3','Na/HCO3','Na/Cl-SO4'],'Ca-Mg/Cl-SO4')); print("water quadrants",(100*q.value_counts(normalize=True)).round(1).to_dict(), d.As.groupby(q.values).median().round(2).to_dict())
# heatmap
v=['As']+list(ION); M=d[v].corr(method='spearman'); f,a=plt.subplots(figsize=(7.2,6.4)); im=a.imshow(M.values,cmap='RdBu_r',vmin=-1,vmax=1); lab=['As']+list(ION.values())
a.set_xticks(range(len(v)),lab,rotation=60,ha='right',fontsize=7.5); a.set_yticks(range(len(v)),lab,fontsize=7.5); a.grid(False)
for i in range(len(v)):
    for j in range(len(v)): a.text(j,i,f"{M.values[i,j]:.2f}",ha='center',va='center',fontsize=5.4,color='white' if abs(M.values[i,j])>.6 else INK)
f.colorbar(im,ax=a,fraction=.04,pad=.02,label=r'Spearman $\rho$'); save(f,'S_correlation_heatmap'); print(M['As'].round(3).to_dict())
# As vs PO4 by class
f,ax=plt.subplots(2,2,figsize=(7.2,5.6),sharex=True,sharey=True,constrained_layout=True)
for a,(l,lo,hi),t in zip(ax.flat,CL,'ABCD'):
    s=d[(d.Depth>=lo)&(d.Depth<hi)]; r=stats.spearmanr(s.As,s['PO43-'],nan_policy='omit')[0]; s=s[(s.As>0)&(s['PO43-']>0)]; X,Y=np.log10(s['PO43-']),np.log10(s.As)
    a.scatter(X,Y,s=8,color='#f2946a',edgecolors=INK,linewidths=.15,alpha=.7,rasterized=True); L=sm.nonparametric.lowess(Y,X,frac=.6); a.plot(L[:,0],L[:,1],color='#7d1a15',lw=2); a.axhline(1,color=INK,ls='--',lw=.8)
    a.set_title(f"{t}   {l},  "+r"$\rho$"+f" = {r:.2f}",fontsize=8.5,loc='left')
f.supxlabel(r'log$_{10}$ PO$_4^{3-}$ (mg L$^{-1}$)',fontsize=9); f.supylabel(r'log$_{10}$ As ($\mu$g L$^{-1}$)',fontsize=9); save(f,'S_phosphate_evidence')
# redox by class
f,ax=plt.subplots(1,4,figsize=(7.4,3.1),constrained_layout=True)
for a,(k,l),t in zip(ax,[('ORP','ORP (mV)'),('DO',r'DO (mg L$^{-1}$)'),('Fe2+',r'Fe$^{2+}$ (mg L$^{-1}$)'),('Mn2+',r'Mn$^{2+}$ (mg L$^{-1}$)')],'ABCD'):
    b=a.boxplot([d.loc[(d.Depth>=lo)&(d.Depth<hi),k].dropna() for _,lo,hi in CL],showfliers=False,patch_artist=True,widths=.6,medianprops=dict(color=INK,lw=1.4))
    for p in b['boxes']: p.set(facecolor=fs.BAR,edgecolor=INK,linewidth=.6,hatch=fs.HATCH_1)
    a.set_xticks(range(1,5),[z[0] for z in CL],rotation=45,ha='right',fontsize=7); a.set_ylabel(l,fontsize=8); a.set_title(t,loc='left',fontsize=9,fontweight='bold')
    r=stats.spearmanr(d.Depth,d[k],nan_policy='omit'); print(k,"rho depth",round(r[0],3),f"{r[1]:.2g}",[round(d.loc[(d.Depth>=lo)&(d.Depth<hi),k].median(),2) for _,lo,hi in CL])
save(f,'S_redox_depth')
# partials controlling for the rest
P=['PO43-','HCO3-','Fe2+','pH','DO']; G=np.zeros((5,4))
for j,(l,lo,hi) in enumerate(CL):
    s=d[(d.Depth>=lo)&(d.Depth<hi)][['As']+P].dropna(); K=s.rank()
    for i,p in enumerate(P):
        Z=np.c_[np.ones(len(K)),K[[u for u in P if u!=p]].values]; e=lambda w:w-Z@np.linalg.lstsq(Z,w,rcond=None)[0]; G[i,j]=np.corrcoef(e(K.As.values),e(K[p].values))[0,1]
f,a=plt.subplots(figsize=(6.4,3.6)); im=a.imshow(G,cmap='RdBu_r',vmin=-.45,vmax=.45,aspect='auto'); a.grid(False); a.set_xticks(range(4),[z[0] for z in CL]); a.set_yticks(range(5),[ION[p] for p in P])
for i in range(5):
    for j in range(4): a.text(j,i,f"{G[i,j]:.2f}",ha='center',va='center',fontsize=9,color='white' if abs(G[i,j])>.32 else INK)
f.colorbar(im,ax=a,label=r'partial Spearman $\rho$ with arsenic'); save(f,'S_mechanism_shift'); print(G.round(3))
