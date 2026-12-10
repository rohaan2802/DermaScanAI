"""Calibrate quality-gate thresholds: real PAD photos vs synthetic blurred/dark copies."""
import os; BASE = os.environ.get('DERMASCAN_BASE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
APP = os.path.join(BASE, 'web_app')
import cv2, numpy as np, pandas as pd, json
D=BASE+'/data'; R=APP+'/ml/results'
m=pd.read_csv(f'{D}/meta_folds.csv'); rows=[]
for n in m.img_id:
    im=cv2.imread(f'{D}/img256/{n}'); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(cv2.GaussianBlur(im,(0,0),4),cv2.COLOR_BGR2GRAY)
    rows.append(dict(sharp=cv2.Laplacian(g,cv2.CV_64F).var(),sharp_blur4=cv2.Laplacian(b,cv2.CV_64F).var(),bright=g.mean()))
q=pd.DataFrame(rows); q['diag']=m.diagnostic
out={'real_sharpness_pct':q.sharp.quantile([.01,.05,.1,.5]).round(2).to_dict(),'blur4_sharpness_pct':q.sharp_blur4.quantile([.5,.9,.95,.99]).round(2).to_dict(),
     'brightness_pct':q.bright.quantile([.005,.01,.05,.5,.95,.99,.995]).round(1).to_dict(),'min_side_px':int(m.orig_h.combine(m.orig_w,min).min())}
for thr in [2,4,6,8,10]:
    out[f'thr_{thr}']=dict(real_rejected_pct=round((q.sharp<thr).mean()*100,2),blur_caught_pct=round((q.sharp_blur4<thr).mean()*100,2))
out['real_sharp_by_class_median']=q.groupby('diag').sharp.median().round(1).to_dict()
json.dump(out,open(f'{R}/quality_calibration.json','w'),indent=1); print(json.dumps(out,indent=1))
