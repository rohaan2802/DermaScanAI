"""Live demo model = frozen ConvNeXt-Tiny (best in CV) + logistic head trained on folds 1-4, folded into head.fc. Fold 0 held out."""
from common import *
import json, warnings; warnings.filterwarnings('ignore')
from app.model import Classifier
B='convnext_tiny.fb_in22k_ft_in1k'; T='shades_of_gray'
m=meta(); y=m.diagnostic.map({c:i for i,c in enumerate(CLASSES)}).values; f=features(B,T); tr=m.fold.values!=0
clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=3000,class_weight='balanced')).fit(f[tr],y[tr])
sc,lr=clf[0],clf[1]; W=lr.coef_/sc.scale_; b=lr.intercept_-(lr.coef_*sc.mean_/sc.scale_).sum(1)
net=timm.create_model(B,pretrained=True,num_classes=6)
with torch.no_grad(): net.head.fc.weight.copy_(torch.tensor(W,dtype=torch.float32)); net.head.fc.bias.copy_(torch.tensor(b,dtype=torch.float32))
p='/workspace/fyp/mid/app/backend/weights/model.pt'
torch.save({'arch':'convnext_tiny','state_dict':net.state_dict(),'size':224,'enhancement':T,'classes':CLASSES,'trained_on':'PAD-UFES-20 folds 1-4 (frozen backbone + LR head)','val':'fold 0'},p)
c=Classifier(p); va=m[~tr]; P=np.array([list(c.predict(cv2.resize(enhance.apply(T,cv2.imread(f'{D}/img256/{n}')),(224,224),interpolation=cv2.INTER_AREA)).values()) for n in va.img_id])
out={'fold0_app_path':metrics(y[~tr],P),'fold0_sklearn':metrics(y[~tr],clf.predict_proba(f[~tr])),'max_prob_diff_app_vs_sklearn':float(np.abs(P-clf.predict_proba(f[~tr])).max()),'n_val':int((~tr).sum())}
json.dump(out,open(f'{R}/live_model.json','w'),indent=1); print(json.dumps(out,indent=1))
