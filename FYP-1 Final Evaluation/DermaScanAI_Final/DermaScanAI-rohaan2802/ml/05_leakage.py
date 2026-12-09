"""How much does a random image-level split inflate results vs patient-level split?"""
from common import *
import json, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
m=meta(); f=features('efficientnet_b0.ra_in1k','shades_of_gray')
y,P=cv_eval(f,m,C=0.1); grouped=metrics(y,P)
m2=m.copy(); m2['fold']=-1
for k,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(m2,m2.diagnostic)): m2.loc[m2.index[te],'fold']=k
leak_pat=np.mean([len(set(m2.patient_id[m2.fold==k])&set(m2.patient_id[m2.fold!=k]))/m2.patient_id[m2.fold==k].nunique() for k in range(5)])
y2,P2=cv_eval(f,m2,C=0.1); rnd=metrics(y2,P2)
out={'patient_grouped':grouped,'random_image_split':rnd,'pct_test_patients_also_in_train_random':leak_pat*100}
json.dump(out,open(f'{R}/leakage.json','w'),indent=1); print(json.dumps(out,indent=1))
