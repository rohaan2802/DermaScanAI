from common import *
import json, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from app import referral
m=meta(); y=m.diagnostic.map({c:i for i,c in enumerate(CLASSES)}).values
res=json.load(open(f'{R}/model_results.json')); T='shades_of_gray'
rows=[]
for b,v in res.items():
    if b=='metadata_only': rows.append(dict(model='metadata only',params_M='',cpu_ms='',**{k:round(x,3) for k,x in v['clf'].items()},bal_acc_sd=round(v['std']['bal_acc'],3))); continue
    rows.append(dict(model=b,params_M=round(v['params_M'],1),cpu_ms=round(v['cpu_ms_per_img']),**{k:round(x,3) for k,x in v['clf'].items()},bal_acc_sd=round(v['std']['bal_acc'],3),
        fusion_bal_acc=round(v['fusion']['bal_acc'],3),fusion_scc_auc=round(v['fusion']['scc_auc'],3)))
df=pd.DataFrame(rows); df.to_csv(f'{R}/model_table.csv',index=False); print(df.to_string())
pid=m.patient_id.values; up=np.unique(pid); idx={p:np.where(pid==p)[0] for p in up}; rng=np.random.default_rng(0)
boots=[np.concatenate([idx[p] for p in rng.choice(up,len(up))]) for _ in range(300)]
def ci(P,key): v=[metrics(y[b],P[b])[key] for b in boots]; return [round(float(np.percentile(v,2.5)),3),round(float(np.percentile(v,97.5)),3)]
def dci(P1,P0,key): v=[metrics(y[b],P1[b])[key]-metrics(y[b],P0[b])[key] for b in boots]; return [round(float(np.percentile(v,2.5)),3),round(float(np.percentile(v,97.5)),3)]
L=lambda n:np.load(f'{R}/P_{n}.npy')
best='convnext_tiny.fb_in22k_ft_in1k'; base='efficientnet_b0.ra_in1k'
Pc,Pb=L(f'{best}_{T}'),L(f'{base}_{T}'); Pf=L('short_image+always_collected_meta')
out={'ci_convnext_bal_acc':ci(Pc,'bal_acc'),'ci_convnext_scc_auc':ci(Pc,'scc_auc'),
 'delta_convnext_vs_effb0_bal_acc':dci(Pc,Pb,'bal_acc'),'delta_convnext_vs_effb0_scc_auc':dci(Pc,Pb,'scc_auc'),
 'delta_vit_vs_convnext_bal_acc':dci(L(f'vit_small_patch16_224.augreg_in21k_ft_in1k_{T}'),Pc,'bal_acc'),
 'ci_fusion_always_bal_acc':ci(Pf,'bal_acc'),'delta_fusion_always_vs_image_bal_acc':dci(Pf,Pc,'bal_acc'),'delta_fusion_always_vs_image_scc_auc':dci(Pf,Pc,'scc_auc')}
for name,P in [('convnext_image',Pc),('convnext_fusion_always',Pf)]:
    cm=confusion_matrix(y,P.argmax(1)); out[f'cm_{name}']=cm.tolist()
    fig,ax=plt.subplots(figsize=(5,4.4)); cmn=cm/cm.sum(1,keepdims=True); ax.imshow(cmn,cmap='Blues',vmin=0,vmax=1)
    for i in range(6):
        for j in range(6): ax.text(j,i,f'{cm[i,j]}\n{cmn[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if cmn[i,j]>.5 else 'black')
    ax.set_xticks(range(6),CLASSES); ax.set_yticks(range(6),CLASSES); ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(name.replace('_',' '))
    fig.tight_layout(); fig.savefig(f'{R}/figs/cm_{name}.png',dpi=130); plt.close(fig)
# accuracy vs latency
d=df[df.cpu_ms!='']; fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(d.cpu_ms.astype(float),d.bal_acc,s=d.params_M.astype(float)*8)
for _,r in d.iterrows(): ax.annotate(r.model.split('.')[0],(float(r.cpu_ms),r.bal_acc),fontsize=7)
ax.set_xlabel('CPU ms / image (batch 1, contended box)'); ax.set_ylabel('balanced accuracy (5-fold patient CV)'); fig.tight_layout(); fig.savefig(f'{R}/figs/model_acc_vs_latency.png',dpi=130)
# referral rule study
def study(P,st,ct,cg):
    referral.SCC_THRESHOLD,referral.CANCER_THRESHOLD,referral.CONF_GATE=st,ct,cg
    lv=np.array([referral.decide(dict(zip(CLASSES,map(float,p))),'PASS')['level'] for p in P]); ref=lv!='LOW'
    s=y==4; c=np.isin(y,[1,2,4]); ben=np.isin(y,[3,5])
    return dict(scc_ref=float(ref[s].mean()),cancer_ref=float(ref[c].mean()),ack_ref=float(ref[y==0].mean()),benign_low=float((~ref)[ben].mean()),overall_ref=float(ref.mean()))
grid=[]
for P,n in [(Pc,'convnext_image'),(Pf,'convnext_fusion_always')]:
    for st in [0.1,0.15,0.2,0.3]:
        for ct in [0.3,0.4,0.5]:
            for cg in [0.5,0.6]: grid.append(dict(model=n,scc_t=st,cancer_t=ct,conf_gate=cg,**{k:round(v,3) for k,v in study(P,st,ct,cg).items()}))
g=pd.DataFrame(grid); g.to_csv(f'{R}/referral_study.csv',index=False)
out['referral_default']=g[(g.scc_t==0.2)&(g.cancer_t==0.4)&(g.conf_gate==0.5)].to_dict('records')
print(g[(g.scc_t==0.2)&(g.cancer_t==0.4)].to_string())
json.dump(out,open(f'{R}/model_analysis.json','w'),indent=1); print(json.dumps({k:v for k,v in out.items() if not k.startswith('cm')}))
