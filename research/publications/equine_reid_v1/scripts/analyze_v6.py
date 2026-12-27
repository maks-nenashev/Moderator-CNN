"""Reproduce and extend V5 metrics from archived scores, no inference."""
import sys,json,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import erf
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True)
def load(p): return pd.read_csv(R/p)
def js(p): return json.loads((R/p).read_text())
def sha(p): return hashlib.sha256((R/p).read_bytes()).hexdigest()
idx=json.loads((R.parent/'source_provenance.json').read_text())
p='runs/equine_v5/'
h='runs/haf2024/'
key=['query_path','gallery_path']
mf=load('external_haf_protocol/0/manifest.csv'); protocol=load('external_haf_protocol/0/pairs.csv')
assert len(mf)==88 and mf.path.is_unique and mf.sha256.is_unique
assert len(protocol)==1936 and not protocol.duplicated(key).any()
assert set(mf[mf.split=='gallery'].video_id).isdisjoint(set(mf[mf.split=='query'].video_id))
assert (mf.groupby(['horse_id','split']).size()==4).all()
assert (protocol.label==(protocol.query_id==protocol.gallery_id)).all()
assert sha('external_haf_protocol/0/manifest.csv')==js(h+'loftr_v1/config.json')['manifest_sha256']
assert sha('external_haf_protocol/0/pairs.csv')==js(h+'loftr_v1/config.json')['protocol_sha256']
D=load(h+'dino_v1/pair_scores.csv').rename(columns={'score':'frozen'})
L=load(h+'loftr_v1/pair_scores.csv')
A=load(p+'metric_v1/haf_pair_scores.csv')
def join(df,new,cols):
 assert set(map(tuple,df[key].values))==set(map(tuple,new[key].values))
 audit=df.merge(new,on=key,validate='one_to_one',suffixes=('','_other'))
 for c in ('label','query_id','gallery_id'):
  if c+'_other' in audit: assert (audit[c]==audit[c+'_other']).all()
 return df.merge(new[key+cols],on=key,validate='one_to_one',sort=False)
df=join(D,L,['inliers_count','latency_ms'])
df=join(df,A,['adapted_score','baseline_score'])
df=join(df,protocol,[])
df['loftr']=np.log1p(df.inliers_count)
df['adapter']=df.adapted_score
configs={}
for n in (1,2,3):
 path=p+f'fusion_model_v{n}/'
 f=load(path+'haf_pair_scores.csv').rename(columns={'fusion_score':f'F{n}'})
 df=join(df,f,[f'F{n}'])
 configs[n]=js(path+'config.json')
 c=configs[n]; x=np.c_[df.adapter if n==3 else df.frozen,df.loftr]
 z=(x-c['training_feature_mean'])/c['training_feature_scale']
 np.testing.assert_allclose(z@c['standardized_coefficients']+c['intercept'],df[f'F{n}'],atol=2e-6,rtol=0)
print('Integrity and all fusion score reconstructions PASS')
# Reconstruct V5 checkpoint inference without executing serialized Python.
cp=R/(p+'metric_v1/metric_head.pt')
assert sha(p+'metric_v1/metric_head.pt')==js(p+'metric_v1/metrics.json')['checkpoint_sha256']
with ZipFile(cp) as z:
 prefix=next(n[:-6] for n in z.namelist() if n.endswith('data/0'))
 assert z.read(prefix+'byteorder')==b'little'
 Wd=np.frombuffer(z.read(prefix+'data/0'),dtype='<f4').reshape(32,384)
 Wu=np.frombuffer(z.read(prefix+'data/1'),dtype='<f4').reshape(384,32)
def norm(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
def adapted(x):
 x=norm(x.astype(np.float32)); t=x@Wd.T
 return norm(x+np.float32(.25)*((t*.5*(1+erf(t/np.sqrt(2.))))@Wu.T))
with np.load(R/(h+'dino_v1/embeddings.npz')) as d:
 hz=adapted(d['embeddings']); hp=d['paths']
with np.load(R/(p+'metric_v1/haf_adapted_embeddings.npz')) as d:
 assert np.array_equal(hp,d['paths'])
 delta=float(np.max(np.abs(hz-d['embeddings'])))
 assert delta<2e-6,delta
dev=load('development_pair_scores.csv')
dev['frozen']=dev.dino_score
dev['loftr']=np.log1p(dev.inliers_count)
for n,c in configs.items():
 xx=np.c_[dev.adapter if n==3 else dev.frozen,dev.loftr]
 dev[f'F{n}']=((xx-c['training_feature_mean'])/c['training_feature_scale'])@c['standardized_coefficients']+c['intercept']
thresholds={'frozen':configs[2]['fixed_thresholds']['dino'],'adapter':configs[3]['fixed_thresholds']['dino'],'loftr':configs[2]['fixed_thresholds']['loftr'],**{f'F{n}':c['fixed_thresholds']['fusion'] for n,c in configs.items()}}
cols=list(thresholds)
cn=df[(df.query_id<=9)&(df.gallery_id<=9)]
sets={'validation':dev[dev.split=='validation'],'test':dev[dev.split=='test'],'HAF':df,'HAF_cross':cn}
metrics=[]; distributions=[]
for s,d in sets.items():
 y=d.label
 for m in cols:
  score=d[m]; fpr,tpr,ts=roc_curve(y,score,drop_intermediate=False); i=np.argmin(abs(fpr-(1-tpr)))
  acc=score>=thresholds[m]
  row=dict(cohort=s,model=m,pairs=len(d),auc=roc_auc_score(y,score),eer=(fpr[i]+1-tpr[i])/2,tar_1pct=max(tpr[fpr<=.01]),threshold=thresholds[m],ta=int(sum(acc&(y==1))),fa=int(sum(acc&(y==0))),tar=acc[y==1].mean(),far=acc[y==0].mean())
  metrics.append(row)
  for label in (0,1):
   v=score[y==label]
   distributions.append(dict(cohort=s,model=m,label=label,n=len(v),mean=v.mean(),sd=v.std(),median=v.median(),p95=v.quantile(.95),p99=v.quantile(.99)))
M=pd.DataFrame(metrics); M.to_csv(O/'verification.csv',index=False)
pd.DataFrame(distributions).to_csv(O/'score_distributions.csv',index=False)
# Compare primary reported exact counts and AUC (float32 reconstruction may make individual ties differ).
for s,j in [('validation','validation'),('test','internal_test'),('HAF','haf_full_cohort'),('HAF_cross','haf_cross_condition')]:
 for n in (1,2,3):
  old=js(p+f'fusion_model_v{n}/metrics.json')[j]
  for m,k in [('adapter' if n==3 else 'frozen','dino'),('loftr','loftr'),(f'F{n}','fusion')]:
   v=M[(M.cohort==s)&(M.model==m)].iloc[0]
   assert abs(v.auc-old[k]['roc_auc'])<.001,(s,m,v.auc,old[k]['roc_auc'])
   if n!=3 or m=='loftr': assert v.fa==old[k]['false_accepts'] and v.ta==old[k]['true_accepts']
# Original exact identity rank vs image rank.
retr=[]
for s,d in [('HAF',df),('HAF_cross',cn)]:
 for m in ['frozen','adapter']:
  rows=[]
  for q,g in d.groupby('query_path',sort=False):
   gg=g.sort_values([m,'gallery_path'],ascending=[False,True]); y=gg.label.to_numpy(); ident=gg.drop_duplicates('gallery_id')
   rows.append([y[0],max(y[:5]),max(ident.label.iloc[:5]),np.sum(np.cumsum(y)/np.arange(1,len(y)+1)*y)/sum(y)])
  vals=np.mean(rows,axis=0)
  retr.append(dict(cohort=s,model=m,n=len(rows),rank1=vals[0],image_hit5=vals[1],identity_hit5=vals[2],image_map=vals[3]))
pd.DataFrame(retr).to_csv(O/'retrieval.csv',index=False)
# Search: reproduce original argsort and tie rule; frozen and adapted K controls.
methods={'frozen_L14':('frozen','inliers_count',14,None),'frozen_L29':('frozen','inliers_count',29,None),
'adapter_L14':('adapter','inliers_count',14,None),'adapter_L29':('adapter','inliers_count',29,None),
'F1':('frozen','F1',thresholds['F1'],None),'F2':('frozen','F2',thresholds['F2'],None),'F3':('adapter','F3',thresholds['F3'],None),
'F2_gate29':('frozen','F2',-np.inf,29),'F3_gate29':('adapter','F3',-np.inf,29),'F2_prefilter29':('frozen','F2',-np.inf,29),'F3_prefilter29':('adapter','F3',-np.inf,29)}
out=[]; per=[]
for cohort,data in [('HAF',df),('HAF_cross',cn)]:
 for method,(global_col,score_col,t,gate) in methods.items():
  for k in [1,3,5,10,20,44]:
   rows=[]
   for unknown in [False,True]:
    for q,g in data.groupby('query_path',sort=False):
     if unknown:g=g[g.label==0]
     short=g.iloc[np.argsort(g[global_col].to_numpy())[::-1][:k]]
     eligible=short[short.inliers_count>=gate] if "prefilter" in method else short
     chosen=eligible if len(eligible) else short
     winner=chosen.iloc[np.argmax(chosen[score_col].to_numpy())]
     accept=bool(winner[score_col]>=t and (gate is None or winner.inliers_count>=gate))
     rows.append(dict(cohort=cohort,model=method,K=k,unknown=unknown,query=q,id=winner.query_id,winner=winner.gallery_path,correct=bool(winner.label),accepted=accept,covered=bool(short.label.any()),effective_k=len(short),score=winner[score_col],inliers=winner.inliers_count,cached_ms=short.latency_ms.sum()))
   a=pd.DataFrame(rows); known=a[~a.unknown]; un=a[a.unknown]; ca=int(sum(known.correct&known.accepted)); wa=int(sum(~known.correct&known.accepted))
   uu=int(un.accepted.sum())
   # For gate model ranking score alone is not the gated decision score; do not report its AUROC.
   auc=None if gate else roc_auc_score(~a.unknown,a.score)
   # Identification-and-rejection rate (correct known acceptance), at attainable <=10% simulated FPIR.
   if gate is None:
    thresholds_q=np.r_[np.inf,np.unique(a.score)[::-1]]
    dir10=max(np.mean(known.correct & (known.score>=tq)) for tq in thresholds_q if np.mean(un.score>=tq)<=.1)
   else:dir10=None
   out.append(dict(cohort=cohort,model=method,K=k,queries=len(known),effective_k_known=known.effective_k.iloc[0],effective_k_unknown=un.effective_k.iloc[0],coverage=int(known.covered.sum()),rank1=int(known.correct.sum()),ca=ca,wa=wa,rejected=len(known)-ca-wa,ufa=uu,unknown_rejected=len(un)-uu,know_unknown_auc=auc,dir_at_fpir10=dir10,cached_ms=known.cached_ms.mean()))
   per.extend(rows)
S=pd.DataFrame(out); S.to_csv(O/'shortlist_sweep.csv',index=False); pd.DataFrame(per).to_csv(O/'query_outcomes.csv',index=False)
# Compare primary K=3 results.
expected={'frozen_L14':(30,24,2,18,9),'adapter_L14':(30,24,3,17,10),'F1':(31,11,0,33,1),'F2':(30,17,0,27,3),'F3':(29,29,11,4,37),'F2_gate29':(30,15,0,29,1),'F3_gate29':(29,12,0,32,2)}
for m,want in expected.items():
 hit=S[(S.cohort=='HAF')&(S.K==3)&(S.model==m)].iloc[0]
 assert tuple(hit[['rank1','ca','wa','rejected','ufa']])==want,(m,hit,want)
# Standardized contributions on different cohorts.
cont=[]
for n in [2,3]:
 c=configs[n]
 for s,d in sets.items():
  xx=np.c_[d.adapter if n==3 else d.frozen,d.loftr]
  v=(xx-c['training_feature_mean'])/c['training_feature_scale']*c['standardized_coefficients']
  for label in (0,1):
   for j,feat in enumerate(['global','geometry']):
    data=v[d.label.to_numpy()==label,j]
    cont.append(dict(model=f'F{n}',cohort=s,label=label,feature=feat,mean=data.mean(),sd=data.std(),median=np.median(data),p95=np.quantile(data,.95)))
pd.DataFrame(cont).to_csv(O/'fusion_contributions.csv',index=False)
# Real empirical ROC plots and score distributions.
colors={'frozen':'#3563a2','adapter':'#198a77','loftr':'#99702a','F1':'#888888','F2':'#863a9d','F3':'#d1493f'}
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
for m in cols:
 f,t,_=roc_curve(df.label,df[m],drop_intermediate=False)
 for ax in axs: ax.step(f,t,where='post',label=f"{m} ({roc_auc_score(df.label,df[m]):.3f})",color=colors[m],lw=1.6)
for ax in axs: ax.set_xlabel('False acceptance rate');ax.set_ylabel('True acceptance rate');ax.grid(alpha=.2)
axs[0].set_title('HAF: full ROC');axs[0].legend(fontsize=8,loc='lower right');axs[1].set(xlim=(0,.05),ylim=(0,.65),title='Low-FAR detail');axs[1].axvline(.01,color='black',ls='--',lw=.8)
fig.savefig(O/'haf_roc.pdf');plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(11,6),layout='constrained',sharex='row')
for i,m in enumerate(['frozen','adapter']):
 for j,s in enumerate(['validation','test','HAF']):
  d=sets[s];ax=axs[i,j]
  bins=np.linspace(-.75,1,37)
  for label,color,name in [(0,'#426da9','Impostor'),(1,'#16836c','Genuine')]:
   ax.hist(d.loc[d.label==label,m],bins=bins,density=True,histtype='step',linewidth=1.8,color=color,label=name)
  ax.axvline(thresholds[m],color='#b64236',ls='--',label='Locked threshold')
  ax.set_title(f'{m} | {s}');ax.grid(alpha=.15)
  if i==1:ax.set_xlabel('Cosine similarity')
  if j==0:ax.set_ylabel('Density')
axs[0,0].legend(fontsize=8)
fig.savefig(O/'cosine_shift.pdf');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for m in ['frozen_L14','frozen_L29','adapter_L29','F2','F3']:
 d=S[(S.cohort=='HAF')&(S.model==m)]
 for ax,key_ in zip(axs,['rank1','ca','ufa']):ax.plot(d.K,d[key_],marker='o',label=m)
for ax,title in zip(axs,['Rank-1 hits','Correct accepts','Simulated unknown false accepts']):
 ax.set(xlabel='Requested shortlist depth K',ylabel='Queries (out of 44)',title=title,xticks=[1,3,5,10,20,44],ylim=(0,44));ax.grid(alpha=.2)
axs[1].legend(fontsize=7)
fig.savefig(O/'shortlist_sweep.pdf');plt.close(fig)
audit={'source_inventory_entries_verified_during_packaging':idx['source_inventory_entries_verified'],'archive_hash_checks':'source checked at packaging; verify release with SHA256SUMS','haf_protocol_checks':'PASS','fusion_score_reconstruction':'PASS','adapter_max_abs_difference':delta,'manifest_frame_spacing_min':int(mf.sort_values('frame').groupby(['horse_id','split']).frame.diff().min()),'frame_indices':mf.groupby(['horse_id','split']).frame.apply(list).to_dict().__str__(),'weight_hashes_recorded_on_user_host':idx['weight_hashes'],'notes':['Original HAF rank-5 uses distinct identities ranked by maximum score, not first five gallery images.','F1 uses decision_function (logit), not probability.','All K thresholds frozen; K=44 caps unknown at 40; cross cohort caps at 36/32.','Simulated unknown score AUROC and DIR@FPIR are descriptive on HAF, not independent open-set performance.','Adapter reconstructed from explicitly inspected raw float32 checkpoint storage, no pickle loading.','Historical F3 gate summary has 13 correct accepts; post-winner gate gives 12, prefilter gate gives 13. Original control script absent; both variants reported explicitly.']}
(O/'audit_summary.json').write_text(json.dumps(audit,indent=2))
print('ADAPTER max error',delta)
print(pd.DataFrame(retr).to_string(index=False))
print(S[(S.cohort=='HAF')&(S.K==3)].to_string(index=False))
print('PASS: V5 primary K=3 counts; additional explicit gate variants and P1 analysis')
