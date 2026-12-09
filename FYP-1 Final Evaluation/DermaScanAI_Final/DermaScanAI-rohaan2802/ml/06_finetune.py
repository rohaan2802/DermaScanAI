"""Short CPU fine-tune for the live demo model (NOT the final model; full training is in the Colab notebook)."""
from common import *
import json, sys, warnings; warnings.filterwarnings('ignore')
import torchvision.transforms.v2 as T
ARCH=sys.argv[1]; TECH=sys.argv[2]; EPOCHS=int(sys.argv[3]); SIZE=int(sys.argv[4]) if len(sys.argv)>4 else 224
torch.manual_seed(0); np.random.seed(0)
m=meta(); m['y']=m.diagnostic.map({c:i for i,c in enumerate(CLASSES)})
MEAN=torch.tensor([0.485,0.456,0.406]).view(3,1,1); STD=torch.tensor([0.229,0.224,0.225]).view(3,1,1)
cache={n:cv2.cvtColor(enhance.apply(TECH,cv2.imread(f'{D}/img256/{n}')),cv2.COLOR_BGR2RGB) for n in m.img_id}
aug=T.Compose([T.RandomResizedCrop(SIZE,scale=(0.7,1.0),antialias=True),T.RandomHorizontalFlip(),T.RandomVerticalFlip(),T.RandomRotation(20),T.ColorJitter(0.1,0.1,0.1)])
ev=T.Compose([T.Resize(SIZE,antialias=True),T.CenterCrop(SIZE)])
class DS(torch.utils.data.Dataset):
    def __init__(s,df,train): s.df,s.train=df.reset_index(drop=True),train
    def __len__(s): return len(s.df)
    def __getitem__(s,i):
        r=s.df.iloc[i]; x=torch.tensor(cache[r.img_id]).permute(2,0,1)
        x=(aug if s.train else ev)(x); return (x.float()/255-MEAN)/STD, r.y
tr,va=m[m.fold!=0],m[m.fold==0]
w=1.0/tr.y.map(tr.y.value_counts()); sampler=torch.utils.data.WeightedRandomSampler(w.values,len(tr),replacement=True)
dl=torch.utils.data.DataLoader(DS(tr,True),32,sampler=sampler,num_workers=4); dv=torch.utils.data.DataLoader(DS(va,False),64,num_workers=4)
net=timm.create_model(ARCH,pretrained=True,num_classes=6)
opt=torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,5e-4,total_steps=EPOCHS*len(dl))
best=(-1,None); hist=[]
def save():
    os.makedirs('/workspace/fyp/mid/app/backend/weights',exist_ok=True)
    torch.save({'arch':ARCH.split('.')[0],'state_dict':best[1],'size':SIZE,'enhancement':TECH,'classes':CLASSES,'trained_on':'PAD-UFES-20 folds 1-4','val':'fold 0'},
               '/workspace/fyp/mid/app/backend/weights/model.pt')
    json.dump({'arch':ARCH,'tech':TECH,'epochs':EPOCHS,'size':SIZE,'history':hist},open(f'{R}/finetune.json','w'),indent=1)
for ep in range(EPOCHS):
    net.train(); t=time.time(); L=0
    for x,yb in dl:
        opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(x),yb,label_smoothing=0.05); loss.backward(); opt.step(); sch.step(); L+=loss.item()
    net.eval(); P=[]
    with torch.no_grad():
        for x,_ in dv: P.append(torch.softmax(net(x),1).numpy())
    P=np.concatenate(P); mt=metrics(va.y.values,P); mt['epoch']=ep; mt['train_loss']=L/len(dl); mt['sec']=time.time()-t; hist.append(mt)
    json.dump({'arch':ARCH,'tech':TECH,'epochs':EPOCHS,'size':SIZE,'history':hist},open(f'{R}/finetune.json','w'),indent=1)
    print({k:round(v,3) for k,v in mt.items()},flush=True)
    if mt['bal_acc']>best[0]: best=(mt['bal_acc'],{k:v.clone() for k,v in net.state_dict().items()}); np.save(f'{R}/P_finetune_fold0.npy',P); save()
