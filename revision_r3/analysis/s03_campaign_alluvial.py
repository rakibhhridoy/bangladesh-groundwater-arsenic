"""Second revision: paired-campaign statistics on the corrected well key, alluvial units
kept separate from Holocene deltaic and Pleistocene units, between-campaign strata on
mapped physiographic units, and counts behind the borehole comparison."""
import os
from pathlib import Path
import pandas as pd, numpy as np, os
from scipy import stats
R=os.environ.get("PAPER1_ROOT", str(Path(__file__).resolve().parents[2])); O=str(Path(__file__).resolve().parents[1]/"output")
out=[]; P=lambda *a:(out.append(" ".join(map(str,a))),print(*a))
d=pd.read_csv(f"{R}/data/integrated/bangladesh_groundwater_arsenic_1807samples_CLEAN.csv")
d['well']=pd.read_csv(f"{O}/r01c_station_wellkey.csv").well.values
k=['Sample ID','Season','Depth','Latitude','Longitude']
g=pd.read_csv(f"{R}/revision_r2/inputs/wells_with_usgs_geology.csv")[k+['GLG','physio']]
q=d.merge(g,on=k,how='left')
P("rows",len(d),len(q),"seasons",d.Season.value_counts().to_dict())
bins=[0,30,80,150,1e4]; labs=['Shallow','Intermediate','Medium-Deep','Deep']
d['dc']=pd.cut(d.Depth,bins,right=False,labels=labs); q['dc']=pd.cut(q.Depth,bins,right=False,labels=labs)
n=d.groupby('well').Season.nunique(); single=n[n==1].index
s=d[d.well.isin(single)]; P("[1] single",len(s),pd.crosstab(s.Season,s.dc).to_dict())
p=d[~d.well.isin(single)].pivot_table(index='well',columns='Season',values='As',aggfunc='median').dropna()
c=list(p.columns); a,b=p[c[0]],p[c[1]]
P("[2] paired",len(p),c,"median",a.median(),b.median(),"mean",round(a.mean(),1),round(b.mean(),1),"higher",c[1],round(100*(b>a).mean(),1),"higher",c[0],round(100*(a>b).mean(),1),"wilcoxon",stats.wilcoxon(a,b).pvalue,"rho",round(stats.spearmanr(a,b)[0],3))
for v in ['PO43-','Fe2+','NO3-']:
    t=d.pivot_table(index='well',columns='Season',values=v,aggfunc='median').dropna(); P("   test-retest",v,len(t),round(stats.spearmanr(t[c[0]],t[c[1]])[0],3))
UN={'dsd','ac','dsl','ppc','dt','afo','rb','rm','QTdd','asl','asc','asd','afy','de','dm','ava','csd'}
HOL={'dsd','ac','dsl','ppc','dt'}; OLD={'afo','rb','rm','QTdd'}; ALL={'asl','asc','asd'}; OTH={'afy','de','dm','ava','csd'}
m=q[q.GLG.isin(UN)]; P("[3] in 17 units: samples",len(m),"wells",m.well.nunique())
w17=m.groupby('well').GLG.nunique(); P("   wells with >1 deposit type (of the 17)",(w17>1).sum(),"any GLG",(q.groupby('well').GLG.nunique()>1).sum())
q['grp']=q.GLG.map(lambda x:'Hol' if x in HOL else 'Ple' if x in OLD else 'Alluvial' if x in ALL else 'Other17' if x in OTH else None)
for lab,dd in [('all',q),('<50 m',q[q.Depth<50]),('>=150',q[q.Depth>=150])]:
    W=dd.dropna(subset=['grp']).groupby('well').agg(g=('grp','first'),ng=('grp','nunique'),As=('As','median'),P=('PO43-','median')); W=W[W.ng==1]
    for z in ['Hol','Alluvial','Other17','Ple']:
        S=dd[dd.grp==z]; V=W[W.g==z]
        P(f"[4] {lab:6s} {z:9s} samples {len(S):4d} exc {100*(S.As>10).mean():5.1f} med As {S.As.median():.2f} PO4 {S['PO43-'].median():.3f} | wells {len(V):3d} exc {100*(V.As>10).mean():5.1f} med {V.As.median():.2f} PO4 {V.P.median():.2f}")
    for x,y in [('Hol','Alluvial'),('Alluvial','Ple')]:
        P(f"     well-level {x} vs {y}: As p={stats.mannwhitneyu(W[W.g==x].As,W[W.g==y].As).pvalue:.2g} PO4 p={stats.mannwhitneyu(W[W.g==x].P.dropna(),W[W.g==y].P.dropna()).pvalue:.2g}")
S=q.dropna(subset=['physio']); r=S.assign(e=S.As>10).groupby(['physio','dc','Season'],observed=True).e.agg(['mean','size']).unstack('Season').dropna()
ok=r[(r['size']>=10).all(axis=1)]; P("[5] strata",len(ok),"higher wet",(ok['mean'][c[1]]>ok['mean'][c[0]]).sum() if 'et' in c[1] else (ok['mean'][c[0]]>ok['mean'][c[1]]).sum(),"equal",(ok['mean'][c[0]]==ok['mean'][c[1]]).sum())
open(f"{O}/s03_summary.txt","w").write("\n".join(out)+"\n")
