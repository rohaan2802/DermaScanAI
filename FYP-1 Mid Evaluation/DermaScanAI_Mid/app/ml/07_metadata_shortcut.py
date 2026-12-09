"""Is the fusion gain real, or a shortcut from *which rows have missing metadata*?"""
from common import *
import json, warnings, sys; warnings.filterwarnings('ignore')
BB=sys.argv[1] if len(sys.argv)>1 else 'efficientnet_b0.ra_in1k'
m=meta(); f=features(BB,'shades_of_gray'); out={}
miss=m.smoke.isna().values
out['missing_rate_by_class']=pd.crosstab(m.diagnostic,miss,normalize='index')[True].round(3).to_dict()
Xfull=meta_matrix(m)
# missingness flag alone
y,P=cv_eval(miss[:,None].astype(float),m); out['missingness_flag_only']=metrics(y,P)
def always(m):  # fields collected for every patient: age, region, 6 symptoms (True/False/UNK)
    X=[m.age.values.astype(float)]
    for c in ['itch','grew','hurt','changed','bleed','elevation']:
        s=m[c].astype(str); X+=[(s=='True').values.astype(float),(s=='UNK').values.astype(float)]
    for r in m.region.value_counts().index: X.append((m.region==r).values.astype(float))
    return np.stack(X,1)
Xa=always(m)
for name,X in [('image_only',f),('image+all_meta',np.hstack([f,Xfull])),('image+always_collected_meta',np.hstack([f,Xa])),('always_collected_meta_only',Xa)]:
    y,P=cv_eval(X,m,C=0.1 if X.shape[1]>100 else 0.5); out[name]=metrics(y,P); np.save(f'{R}/P_short_{name}.npy',P)
# complete-metadata subset: no missingness signal possible
sub=m[~miss].reset_index(drop=True); fs=f[~miss]; Xs=Xfull[~miss]
for name,X in [('subset_image_only',fs),('subset_image+all_meta',np.hstack([fs,Xs]))]:
    y,P=cv_eval(X,sub,C=0.1); out[name]=metrics(y,P)
out['subset_class_counts']=sub.diagnostic.value_counts().to_dict(); out['backbone']=BB
json.dump(out,open(f'{R}/metadata_shortcut.json','w'),indent=1)
for k,v in out.items():
    print(k, {a:round(b,3) for a,b in v.items()} if isinstance(v,dict) and 'bal_acc' in v else v)
