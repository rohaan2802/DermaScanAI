from common import *
import json, sys, warnings; warnings.filterwarnings('ignore')
TECH=sys.argv[1] if len(sys.argv)>1 else 'none'
BB=['mobilenetv3_large_100.ra_in1k','efficientnet_b0.ra_in1k','efficientnet_b3.ra2_in1k','resnet50.a1_in1k','densenet121.ra_in1k',
    'convnext_tiny.fb_in22k_ft_in1k','vit_small_patch16_224.augreg_in21k_ft_in1k','swin_tiny_patch4_window7_224.ms_in22k_ft_in1k']
m=meta(); res={}; Xm=meta_matrix(m)
p=f'{R}/model_results.json'
if os.path.exists(p): res=json.load(open(p))
y,P=cv_eval(Xm,m,C=0.5); res['metadata_only']=dict(clf=metrics(y,P),std=fold_std(y,P,m)); np.save(f'{R}/P_metadata_only.npy',P)
for b in BB:
    f=features(b,TECH); net,_=get_model(b)
    params=sum(p.numel() for p in net.parameters())/1e6
    x=torch.randn(1,3,224,224); 
    with torch.no_grad():
        for _ in range(3): net(x)
        t=time.time(); [net(x) for _ in range(10)]; ms=(time.time()-t)/10*1000
    y,P=cv_eval(f,m,C=0.1); np.save(f'{R}/P_{b}_{TECH}.npy',P)
    yf,Pf=cv_eval(np.hstack([f,Xm]),m,C=0.1); np.save(f'{R}/P_{b}_{TECH}_fusion.npy',Pf)
    res[b]=dict(params_M=params,cpu_ms_per_img=ms,feat_dim=f.shape[1],clf=metrics(y,P),std=fold_std(y,P,m),fusion=metrics(yf,Pf),fusion_std=fold_std(yf,Pf,m),tech=TECH)
    print(b,round(params,1),round(ms),{k:round(v,3) for k,v in res[b]['clf'].items()},'| fusion',{k:round(v,3) for k,v in res[b]['fusion'].items()},flush=True)
    json.dump(res,open(p,'w'),indent=1)

