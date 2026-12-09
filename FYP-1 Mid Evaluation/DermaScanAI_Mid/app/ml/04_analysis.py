"""Tables, figures and patient-level bootstrap CIs for enhancement + model studies."""
from common import *
import json, warnings, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; warnings.filterwarnings('ignore')
m=meta(); y=m.diagnostic.map({c:i for i,c in enumerate(CLASSES)}).values; s=CLASSES.index('SCC')
pats=m.patient_id.values; up=np.unique(pats); idx_by_p={p:np.where(pats==p)[0] for p in up}
rng=np.random.RandomState(1); BOOT=[np.concatenate([idx_by_p[p] for p in rng.choice(up,len(up))]) for _ in range(300)]
def boot_diff(Pa,Pb):
    out={'bal_acc':[], 'scc_auc':[]}
    for b in BOOT:
        ya=y[b]
        out['bal_acc'].append(balanced_accuracy_score(ya,Pa[b].argmax(1))-balanced_accuracy_score(ya,Pb[b].argmax(1)))
        out['scc_auc'].append(roc_auc_score(ya==s,Pa[b][:,s])-roc_auc_score(ya==s,Pb[b][:,s]))
    return {k:[round(float(np.percentile(v,2.5)),3),round(float(np.percentile(v,97.5)),3)] for k,v in out.items()}
E=json.load(open(f'{R}/enhancement_results.json')); base=np.load(f'{R}/P_enh_none.npy'); rows=[]
for t,v in E.items():
    P=np.load(f'{R}/P_enh_{t}.npy'); ci=boot_diff(P,base) if t!='none' else {'bal_acc':[0,0],'scc_auc':[0,0]}
    r={'technique':t,**{k:round(x,3) for k,x in v['clf'].items()},'bal_acc_sd':round(v['clf_fold_std']['bal_acc'],3),
       'd_bal_acc_CI95':ci['bal_acc'],'d_scc_auc_CI95':ci['scc_auc'],**{k:round(x,2) for k,x in v['iq'].items()}}
    rows.append(r)
T=pd.DataFrame(rows).sort_values('scc_auc',ascending=False); T.to_csv(f'{R}/enhancement_table.csv',index=False)
print(T[['technique','bal_acc','bal_acc_sd','macro_f1','scc_recall','scc_auc','macro_auc','d_bal_acc_CI95','d_scc_auc_CI95']].to_string(index=False))
print(T[['technique','entropy','rms_contrast','sharpness_lapvar','colourfulness','colour_cast','ssim_vs_orig','psnr_vs_orig','ms_per_img_256']].to_string(index=False))
# correlation: do IQ metrics predict classifier gain?
from scipy.stats import spearmanr
for q in ['entropy','rms_contrast','sharpness_lapvar','colourfulness','colour_cast','ssim_vs_orig']:
    print('spearman',q,'vs scc_auc',round(spearmanr(T[q],T.scc_auc).correlation,2),' vs bal_acc',round(spearmanr(T[q],T.bal_acc).correlation,2))
# figures
fig,ax=plt.subplots(figsize=(8,4)); Ts=T.sort_values('bal_acc'); ax.barh(Ts.technique,Ts.bal_acc,xerr=Ts.bal_acc_sd,color='#7a9cc6'); ax.axvline(E['none']['clf']['bal_acc'],color='k',ls='--',lw=1,label='no enhancement')
ax.set_xlabel('balanced accuracy (5-fold patient CV, EfficientNet-B0 frozen + LR)'); ax.set_xlim(0.4,0.58); ax.legend(); plt.tight_layout(); plt.savefig(f'{R}/figs/enh_bal_acc.png',dpi=130)
fig,ax=plt.subplots(figsize=(8,4)); Ts=T.sort_values('scc_auc'); ax.barh(Ts.technique,Ts.scc_auc,color='#c67a7a'); ax.axvline(E['none']['clf']['scc_auc'],color='k',ls='--',lw=1); ax.set_xlim(0.55,0.75); ax.set_xlabel('SCC one-vs-rest AUC'); plt.tight_layout(); plt.savefig(f'{R}/figs/enh_scc_auc.png',dpi=130)
ex=m[m.diagnostic=='SCC'].img_id.iloc[3]; techs=list(E.keys()); fig,axs=plt.subplots(2,7,figsize=(14,4.4))
for a,t in zip(axs.ravel(),techs):
    a.imshow(cv2.cvtColor(enhance.apply(t,cv2.imread(f'{D}/img256/{ex}')),cv2.COLOR_BGR2RGB)); a.set_title(t,fontsize=8); a.axis('off')
plt.tight_layout(); plt.savefig(f'{R}/figs/enh_examples_scc.png',dpi=110)
json.dump({r['technique']:r for r in rows},open(f'{R}/enhancement_summary.json','w'),indent=1,default=str)
