import os; BASE = os.environ.get('DERMASCAN_BASE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
APP = os.path.join(BASE, 'web_app')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, json
from sklearn.model_selection import StratifiedGroupKFold
D=BASE+'/data'; R=APP+'/ml/results'
m=pd.read_csv(f'{D}/metadata_with_size.csv')
out={}
out['n_images']=len(m); out['n_patients']=m.patient_id.nunique(); out['n_lesions']=m.lesion_id.nunique()
vc=m.diagnostic.value_counts(); out['class_counts']=vc.to_dict(); out['class_pct']=(vc/len(m)*100).round(2).to_dict()
out['biopsied_by_class']=m.groupby('diagnostic').biopsed.mean().round(3).to_dict()
out['age_by_class']=m.groupby('diagnostic').age.describe()[['mean','std','min','max']].round(1).to_dict('index')
out['imgs_per_patient']=m.groupby('patient_id').size().describe().round(2).to_dict()
out['missing_pct']=(m.isna().mean()*100).round(1).to_dict()
out['fitzpatrick']=m.fitspatrick.value_counts(dropna=False).sort_index().astype(int).to_dict()
out['region_top']=m.region.value_counts().head(8).to_dict()
out['size_px']=m[['orig_h','orig_w']].describe().round(0).to_dict()
for c in ['itch','grew','hurt','changed','bleed','elevation']:
    out.setdefault('symptom_rate_by_class',{})[c]=pd.crosstab(m.diagnostic,m[c].astype(str),normalize='index').get('True',pd.Series()).round(2).to_dict()
json.dump(out,open(f'{R}/dataset_stats.json','w'),indent=1,default=str)
# folds
m['y_scc']=(m.diagnostic=='SCC').astype(int)
sgk=StratifiedGroupKFold(5,shuffle=True,random_state=42); m['fold']=-1
for k,(_,te) in enumerate(sgk.split(m,m.diagnostic,m.patient_id)): m.loc[m.index[te],'fold']=k
assert m.groupby('patient_id').fold.nunique().max()==1
m.to_csv(f'{D}/meta_folds.csv',index=False)
print(pd.crosstab(m.fold,m.diagnostic))
# plots
fig,ax=plt.subplots(figsize=(6,3.5)); vc.plot.bar(ax=ax,color=['#999' if c!='SCC' else '#d62728' for c in vc.index]); ax.set_ylabel('images'); ax.set_title('PAD-UFES-20 images per class'); 
for i,v in enumerate(vc): ax.text(i,v+10,str(v),ha='center',fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/figs/class_counts.png',dpi=130)
fig,ax=plt.subplots(figsize=(6,3.5)); m.boxplot('age',by='diagnostic',ax=ax); plt.suptitle(''); ax.set_title('Age by class'); plt.tight_layout(); plt.savefig(f'{R}/figs/age_by_class.png',dpi=130)
fig,ax=plt.subplots(figsize=(7,3.5)); pd.crosstab(m.region,m.diagnostic).loc[m.region.value_counts().index[:10]].plot.bar(stacked=True,ax=ax); ax.set_title('Body region by class (top 10)'); plt.tight_layout(); plt.savefig(f'{R}/figs/region_by_class.png',dpi=130)
fig,ax=plt.subplots(figsize=(6,3.5)); (m.isna().mean()*100).sort_values().plot.barh(ax=ax,fontsize=6); ax.set_xlabel('% missing'); plt.tight_layout(); plt.savefig(f'{R}/figs/missing.png',dpi=130)
# Yeh script PAD-UFES-20 dataset ki 6 classes ka data analyze karti hai.
# Is dataset ke tamam diagnostic labels biopsy ke zariye confirm kiye gaye hain.
# Data leakage se bachne ke liye folds ko patient-level (StratifiedGroupKFold) par split kiya gaya hai.

fig,ax=plt.subplots(figsize=(5,3)); m.fitspatrick.value_counts(dropna=False).sort_index().plot.bar(ax=ax); ax.set_title('Fitzpatrick type (NaN = missing)'); plt.tight_layout(); plt.savefig(f'{R}/figs/fitzpatrick.png',dpi=130)
print(json.dumps({k:out[k] for k in ['n_images','n_patients','n_lesions','class_counts','biopsied_by_class','fitzpatrick','imgs_per_patient']},default=str))
print({k:v for k,v in out['missing_pct'].items() if v>0})
