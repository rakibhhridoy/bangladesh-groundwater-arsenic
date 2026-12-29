"""Second revision: one-value-per-well versions of every deposit-type and depth test,
matched pairs, iron partial correlations with intervals, Moran's I on corrected
coordinates, mapped physiographic units, and between-campaign strata."""
import os
from pathlib import Path
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from scipy.stats import rankdata
from statsmodels.stats.contingency_tables import StratifiedTable
import statsmodels.api as sm
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=f"{R}/revision_r3/output"; P4,FE='PO43-','Fe2+'
out=[]; P=lambda *a:(out.append(" ".join(map(str,a))),print(*a,flush=True))
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv"); d['well']=pd.read_csv(f"{O}/r01c_station_wellkey.csv").well.values
k=['Sample ID','Season','Depth','Latitude','Longitude']
g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv").merge(d[k+['well']],on=k,how='left'); assert g.well.notna().all()
HOL={'dsd','ac','dsl','ppc','dt'}; OLD={'afo','rb','rm','QTdd'}; LAB=HOL|OLD|{'asl','asc','asd','afy','de','dm','ava','csd'}
g['age']=np.where(g.GLG.isin(HOL),'H',np.where(g.GLG.isin(OLD),'O','x')); cut=lambda s:pd.cut(s,[0,30,80,150,1e4],right=False,labels=['Shallow','Intermediate','Medium-Deep','Deep'])
ex=lambda q:100*(q.As>10).mean(); mw=lambda a,b:stats.mannwhitneyu(a,b).pvalue
P("polygon coverage: seventeen units",g.GLG.isin(LAB).sum(),"water",(g.GLG=='H2O').sum(),"lake",(g.GLG=='lake').sum(),"unclassified U",(g.GLG=='U').sum(),"other minor units",(~g.GLG.isin(LAB|{'H2O','lake','U'})).sum(),g.GLG[~g.GLG.isin(LAB|{'H2O','lake','U'})].nunique())
na=g.groupby('well').age.nunique(); keep=g[~g.well.isin(na[na>1].index)]
P("wells spanning age groups, dropped at well level:",(na>1).sum())
w=keep.groupby('well').agg(As=('As','median'),P=(P4,'median'),Depth=('Depth','median'),age=('age','first'),GLG=('GLG','first'),n=('As','size')).reset_index(); w['dc']=cut(w.Depth)
h,o=w[w.age=='H'],w[w.age=='O']
P(f"\n[1] well medians: Hol {len(h)} wells {ex(h):.1f}% med As {h.As.median():.2f} P {h.P.median():.2f} | Pleist {len(o)} {ex(o):.1f}% med As {o.As.median():.2f} P {o.P.median():.2f} | MWU As p={mw(h.As,o.As):.1e} P p={mw(h.P,o.P):.1e}")
tabs=[]
for c in ['Shallow','Intermediate','Medium-Deep','Deep']:
    a,b=h[h.dc==c],o[o.dc==c]; P(f"  {c}: Hol {len(a)} {ex(a):.1f}% Pl {len(b)} {ex(b):.1f}% | As p={mw(a.As,b.As):.1e} PO4 p={mw(a.P,b.P):.1e}")
    tabs.append(np.array([[(a.As>10).sum(),(a.As<=10).sum()],[(b.As>10).sum(),(b.As<=10).sum()]])+0.5)
st=StratifiedTable(tabs); P(f"  MH OR {st.oddsratio_pooled:.1f} CI {np.round(st.oddsratio_pooled_confint(),1)} homogeneity p {st.test_equal_odds().pvalue:.2f}")
for c in (30,50,70): a,b=h[h.Depth<c],o[o.Depth<c]; P(f"  <{c} m Hol {len(a)} {ex(a):.1f}% Pl {len(b)} {ex(b):.1f}% As p={mw(a.As,b.As):.1e} PO4 p={mw(a.P,b.P):.1e}")
def kw(q,by,v): 
    s=[x[v].values for _,x in q.groupby(by,observed=True) if len(x)>=10]; H,p=stats.kruskal(*s); return f"H={H:.1f} p={p:.1e} eps2={(H-len(s)+1)/(sum(map(len,s))-len(s)):.3f} k={len(s)}"
u=w[w.GLG.isin(LAB)]; P("  deposit As",kw(u,'GLG','As'),"| PO4",kw(u,'GLG','P')); P("  depth class As, all wells",kw(w,'dc','As'))
def match(h,o):
    used=set(); pr=[]
    for i,r in o.sort_values('Depth').iterrows():
        c=h[~h.index.isin(used)]; j=(c.Depth-r.Depth).abs().idxmin()
        if abs(c.loc[j,'Depth']-r.Depth)<=5: used.add(j); pr.append((i,j))
    return o.loc[[a for a,_ in pr]],h.loc[[b for _,b in pr]]
P("\n[2] matched pairs"); H,OO=g[g.age=='H'],g[g.age=='O']
for lab,a,b in (("samples",H,OO),("wells",h,o)):
    x,y=match(a,b); dd=(x.Depth.values-y.Depth.values); P(f"  {lab}: {len(x)} pairs of {len(b)} Pleist | distinct wells Pl {x.well.nunique()} Hol {y.well.nunique()} | Hol {ex(y):.1f}% Pl {ex(x):.1f}% | Wilcoxon p={stats.wilcoxon(x.As.values,y.As.values).pvalue:.1e} | median depth {x.Depth.median():.0f}/{y.Depth.median():.0f} median |dz| {np.median(abs(dd)):.2f} max {abs(dd).max():.2f} | unmatched depths {sorted(b.Depth[~b.index.isin(x.index)].round(0).tolist())}")
P("\n[3] iron partial correlation with cluster bootstrap CIs (1000)")
def pr(a,b,c):
    C=np.c_[np.ones(len(a)),rankdata(c)]; r=lambda v:v-C@np.linalg.lstsq(C,v,rcond=None)[0]; return np.corrcoef(r(rankdata(a)),r(rankdata(b)))[0,1]
g['dc']=cut(g.Depth); rows=[]
for ag,G in (('All',g),('Hol',g[g.age=='H'])):
    for c in ['Shallow','Intermediate','Medium-Deep','Deep']:
        q=G[G.dc==c]; M=np.c_[q.As.clip(lower=0.1),q[FE],q[P4]];  # arsenic below 0.1 ug/L tied, as in r03
        ix=[np.flatnonzero(q.well.values==z) for z in q.well.unique()]; rng=np.random.default_rng(42); b=[]
        for _ in range(1000): s=M[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])]; b.append((pr(s[:,0],s[:,1],s[:,2]),pr(s[:,0],s[:,2],s[:,1])))
        lo,hi=np.percentile(b,[2.5,97.5],axis=0); rows.append(dict(group=ag,dc=c,n=len(q),wells=len(ix),fe=pr(*M.T),fe_lo=lo[0],fe_hi=hi[0],po4=pr(M[:,0],M[:,2],M[:,1]),po4_lo=lo[1],po4_hi=hi[1]))
t=pd.DataFrame(rows).round(3); t.to_csv(f"{O}/s02_iron_partials.csv",index=False); P(t.to_string())
P("\n[4] well-median correlations"); m=d[(d.pH<14)&(d.DO<25)].groupby('well')[['As',P4,FE,'HCO3-','Depth']].median(); m['dc']=cut(m.Depth)
for c,q in [('All',m)]+list(m.groupby('dc',observed=True)): P(f"  {c} n={len(q)}",{v:round(stats.spearmanr(q.As,q[v])[0],3) for v in (P4,FE,'HCO3-')},"As-P|Fe",round(pr(q.As,q[P4],q[FE]),3))
P("\n[5] Moran's I, 8 nearest neighbours, corrected coordinates")
from libpysal.weights import KNN; from esda.moran import Moran
d['dc']=cut(d.Depth)
for c,q in d.groupby('dc',observed=True): 
    K=KNN.from_array(q[['Latitude','Longitude']].values,k=8); K.transform='r'; np.random.seed(42); mi=Moran(q.As.values,K,permutations=999); P(f"  {c} I={mi.I:.3f} p={mi.p_sim:.3f}")
P("\n[6] mapped physiographic units"); q=g[g.physio.notna()]; z=q.groupby('physio').agg(n=('As','size'),mean=('As','mean'),median=('As','median'),ex=('As',lambda x:100*(x>10).mean())); P(z.sort_values('mean',ascending=False).round(1).to_string())
s=q.groupby(['physio','dc','Season'],observed=True).As.agg(['size',lambda x:100*(x>10).mean()]).unstack('Season'); s.columns=['nD','nW','eD','eW']; s=s[(s.nD>=10)&(s.nW>=10)]; P("  strata >=10 per campaign",len(s),"wet higher",(s.eW>s.eD).sum(),"equal",(s.eW==s.eD).sum()); P(s.sort_values('eW').tail(3).round(1).to_string())
P("\n[7] CBE exclusion by mapped unit"); d2=q.assign(bad=q.CBE_abs_percent>10); z=d2.groupby('physio').bad.agg(['size','sum','mean']); P(z.sort_values('mean').round(3).to_string()); z=z[z['size']>=20]; P("chi2 p",stats.chi2_contingency(np.c_[z['sum'],z['size']-z['sum']])[1])
open(f"{O}/s02_summary.txt","w").write("\n".join(out))
