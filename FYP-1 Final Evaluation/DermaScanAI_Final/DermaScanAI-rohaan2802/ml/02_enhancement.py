from common import *
import json, warnings; warnings.filterwarnings('ignore')
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr
m=meta(); rng=np.random.RandomState(0); sub=rng.choice(len(m),300,replace=False)
def iq(o,e):
    g=cv2.cvtColor(e,cv2.COLOR_BGR2GRAY); h=np.bincount(g.ravel(),minlength=256)/g.size; h=h[h>0]
    lab=cv2.cvtColor(e,cv2.COLOR_BGR2LAB).astype(float); b,gg,r=[e[...,i].astype(float) for i in range(3)]
    rg=r-gg; yb=0.5*(r+gg)-b
    return dict(entropy=-(h*np.log2(h)).sum(), rms_contrast=g.std(), sharpness_lapvar=cv2.Laplacian(g,cv2.CV_64F).var(),
      colourfulness=np.sqrt(rg.std()**2+yb.std()**2)+0.3*np.sqrt(rg.mean()**2+yb.mean()**2),
      colour_cast=np.hypot(lab[...,1].mean()-128,lab[...,2].mean()-128), mean_lum=g.mean(),
      ssim_vs_orig=ssim(cv2.cvtColor(o,cv2.COLOR_BGR2GRAY),g,data_range=255), psnr_vs_orig=psnr(o,e,data_range=255) if not np.array_equal(o,e) else 99.0)
res={}
for t in enhance.TECHNIQUES:
    rows=[]; tt=0
    for i in sub:
        o=cv2.imread(f'{D}/img256/{m.img_id[i]}'); s=time.time(); e=enhance.apply(t,o); tt+=time.time()-s; rows.append(iq(o,e))
    q=pd.DataFrame(rows).mean().to_dict(); q['ms_per_img_256']=tt/len(sub)*1000
    f=features('efficientnet_b0.ra_in1k',t); y,P=cv_eval(f,m,C=0.1); mt=metrics(y,P); sd=fold_std(y,P,m)
    np.save(f'{R}/P_enh_{t}.npy',P)
    res[t]=dict(iq=q,clf=mt,clf_fold_std=sd); print(t,{k:round(v,3) for k,v in mt.items()},flush=True)
    json.dump(res,open(f'{R}/enhancement_results.json','w'),indent=1)
