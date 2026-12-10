import sys, os, numpy as np, pandas as pd, cv2, torch, timm, time
import os; BASE = os.environ.get('DERMASCAN_BASE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
APP = os.path.join(BASE, 'web_app')
sys.path.insert(0,APP+'/backend')
from app import enhance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,f1_score,recall_score,precision_score,roc_auc_score,confusion_matrix
D=BASE+'/data'; R=APP+'/ml/results'; F=f'{D}/feats'; os.makedirs(F,exist_ok=True)
torch.set_num_threads(8)
CLASSES=['ACK','BCC','MEL','NEV','SCC','SEK']
def meta(): return pd.read_csv(f'{D}/meta_folds.csv')
_models={}
def get_model(name):
    if name not in _models:
        m=timm.create_model(name,pretrained=True,num_classes=0).eval()
        cfg=timm.data.resolve_data_config({},model=m); _models[name]=(m,cfg)
    return _models[name]
def load(n,tech,size):
    im=cv2.imread(f'{D}/img256/{n}'); im=enhance.apply(tech,im)
    im=cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
def features(backbone,tech,size=224,bs=32):
    p=f'{F}/{backbone}__{tech}__{size}.npy'
    if os.path.exists(p): return np.load(p)
    m,cfg=get_model(backbone); mean=np.array(cfg['mean']);std=np.array(cfg['std'])
    names=meta().img_id.tolist(); out=[]; t=time.time()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        for i in range(0,len(names),bs):
            ims=list(ex.map(lambda n:load(n,tech,size),names[i:i+bs]))
            x=(np.stack(ims)/255.0-mean)/std; x=torch.tensor(x,dtype=torch.float32).permute(0,3,1,2)
            with torch.no_grad(): out.append(m(x).numpy())
    f=np.concatenate(out).astype(np.float32); np.save(p,f); print(f'{backbone}/{tech}: {f.shape} {time.time()-t:.0f}s',flush=True); return f
def meta_matrix(m):
    num=['age','diameter_1','diameter_2','fitspatrick']
    boo=['smoke','drink','pesticide','skin_cancer_history','cancer_history','has_piped_water','has_sewage_system','itch','grew','hurt','changed','bleed','elevation']
    X=[]
    for c in num: v=pd.to_numeric(m[c],errors='coerce'); X+= [v.fillna(v.median()).values, v.isna().values.astype(float)]
    for c in boo:
        s=m[c].astype(str); X+=[(s=='True').values.astype(float),(~s.isin(['True','False'])).values.astype(float)]
    X+= [ (m.gender==g).values.astype(float) for g in ['MALE','FEMALE']]
    for r in m.region.value_counts().index: X.append((m.region==r).values.astype(float))
    return np.stack(X,1)
def cv_eval(X,m,C=1.0):
    y=m.diagnostic.map({c:i for i,c in enumerate(CLASSES)}).values; P=np.zeros((len(y),6))
    for k in range(5):
        tr,te=m.fold.values!=k,m.fold.values==k
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=3000,class_weight='balanced'))
        clf.fit(X[tr],y[tr]); P[te]=clf.predict_proba(X[te])
    return y,P
def metrics(y,P):
    pr=P.argmax(1); s=CLASSES.index('SCC'); per=[]
    for k in range(5): pass
    return dict(bal_acc=balanced_accuracy_score(y,pr),macro_f1=f1_score(y,pr,average='macro'),
        scc_recall=recall_score(y==s,pr==s),scc_precision=precision_score(y==s,pr==s,zero_division=0),
        scc_f1=f1_score(y==s,pr==s),macro_auc=roc_auc_score(y,P,multi_class='ovr'),scc_auc=roc_auc_score(y==s,P[:,s]),
        cancer_recall=recall_score(np.isin(y,[1,2,4]),np.isin(pr,[1,2,4])))
def fold_std(y,P,m):
    import numpy as np
    r=[metrics(y[m.fold.values==k],P[m.fold.values==k]) for k in range(5)]
    return {k:float(np.std([x[k] for x in r])) for k in r[0]}
