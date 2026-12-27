from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from sklearn.metrics import roc_auc_score,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
R=Path(sys.argv[1]); M=R/'mega'; O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True); (O/'figures').mkdir(exist_ok=True)
keys=['query_path','gallery_path']
p=pd.read_csv(R/'external_haf_protocol/0/pairs.csv')
b=pd.read_csv(R/'runs/haf2024/dino_v1/pair_scores.csv')
a=pd.read_csv(R/'runs/equine_v5/metric_v1/haf_pair_scores.csv')
p=p.merge(b[keys+['score']],on=keys,validate='one_to_one').rename(columns={'score':'Frozen DINOv2'})
p=p.merge(a[keys+['adapted_score']],on=keys,validate='one_to_one').rename(columns={'adapted_score':'Adapter (seed 42)'})
rows=[]
for sub,name in [('megadescriptor_config_v1','MD-Config'),('megadescriptor_square_v1','MD-Square')]:
 d=M/sub;j=json.loads((d/'metrics.json').read_text())
 for f,k in [('manifest.csv','manifest_sha256'),('pairs.csv','protocol_sha256')]:
  assert hashlib.sha256((R/'external_haf_protocol/0'/f).read_bytes()).hexdigest()==j[k]
 s=pd.read_csv(d/'pair_scores.csv')
 assert len(s)==1936 and not s.duplicated(keys).any()
 s=s.merge(p[keys+['label','query_id','gallery_id']],on=keys,validate='one_to_one',suffixes=('','_orig'))
 for k in ['label','query_id','gallery_id']: assert (s[k]==s[k+'_orig']).all()
 p=p.merge(s[keys+['score']].rename(columns={'score':name}),on=keys,validate='one_to_one')
 for cohort, q in [('full_cohort',s),('cross_condition_subset',s[(s.query_id<=9)&(s.gallery_id<=9)&(s.query_condition!=s.gallery_condition)])]:
  y=q.label; scores=q.score; auc=roc_auc_score(y,scores)
  fpr,tpr,_=roc_curve(y,scores,drop_intermediate=False)
  idx=np.argmin(abs(fpr-(1-tpr)))
  rr=[]; h5=[]; ap=[]
  for _,g in q.groupby('query_path'):
   g=g.sort_values(['score','gallery_path'],ascending=[False,True]); labels=g.label.to_numpy(); h5.append(labels[:5].any()); ap.append(np.sum(np.cumsum(labels)/np.arange(1,len(labels)+1)*labels)/labels.sum())
   gi=g.groupby('gallery_id').score.max().reset_index().sort_values(['score','gallery_id'],ascending=[False,True]); rr.append(list(gi.gallery_id).index(g.query_id.iloc[0])+1)
  row=dict(model=name,cohort=cohort,roc_auc=auc,eer_approx=(fpr[idx]+1-tpr[idx])/2,tar_at_far_1pct=max(tpr[fpr<=.01]),rank_1=np.mean(np.array(rr)<=1),rank_5=np.mean(np.array(rr)<=5),image_map=np.mean(ap),image_hit5=np.mean(h5))
  for k in ['roc_auc','eer_approx','tar_at_far_1pct','rank_1','rank_5','image_map']: assert abs(row[k]-j[cohort][k])<1e-10,(k,row[k],j[cohort][k])
  rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(O/'mega_verified.csv',index=False)
# paired, identity-block bootstrap with same design; conditional on fixed embeddings
rng=np.random.default_rng(42); results={}
for c,g in [('full',p),('cross',p[(p.query_id<=9)&(p.gallery_id<=9)])]:
 ids=sorted(set(g.query_id)); hi=g.query_id.to_numpy()-1; hj=g.gallery_id.to_numpy()-1; y=g.label.to_numpy()
 names=['Frozen DINOv2','Adapter (seed 42)','MD-Config','MD-Square']; vals=g[names].to_numpy()
 boot=[]
 for k in range(5000):
  m=np.bincount(rng.choice(ids,len(ids),replace=True),minlength=max(ids)+1)[1:]
  w=np.where(y==1,m[hi],m[hi]*m[hj])
  if len(set(y[w>0]))<2:continue
  boot.append([roc_auc_score(y,vals[:,i],sample_weight=w) for i in range(len(names))])
 boot=np.array(boot)
 results[c]={}
 for i,j in [(1,2),(1,3),(0,3),(3,2)]:
  results[c][names[i]+' minus '+names[j]]={'delta':float(roc_auc_score(y,vals[:,i])-roc_auc_score(y,vals[:,j])),'ci95':np.quantile(boot[:,i]-boot[:,j],[.025,.975]).tolist()}
(O/'mega_bootstrap.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for n,col in zip(names,['#3464a0','#008a76','#a16b33','#8b55a6']):
 f,t,_=roc_curve(p.label,p[n]); auc=roc_auc_score(p.label,p[n])
 for i,a in enumerate(ax):a.step(f,t,where='post',label=f'{n} ({auc:.3f})',color=col)
for a in ax:a.grid(alpha=.22);a.set_xlabel('False acceptance rate');a.set_ylabel('True acceptance rate')
ax[0].set(xlim=(0,1),ylim=(0,1));ax[0].legend(fontsize=8,loc='lower right');ax[1].set(xlim=(0,.05),ylim=(0,.65));ax[1].axvline(.01,color='k',linestyle='--',linewidth=.8)
fig.tight_layout();fig.savefig(O/'figures/mega_roc.pdf')
