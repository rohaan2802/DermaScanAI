import os; BASE = os.environ.get('DERMASCAN_BASE', os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
APP = os.path.join(BASE, 'web_app')
import pandas as pd, cv2, os, numpy as np, glob
from concurrent.futures import ProcessPoolExecutor
D=BASE+'/data'; os.makedirs(f'{D}/img256',exist_ok=True)
paths={os.path.basename(p):p for p in glob.glob(f'{D}/raw/images/imgs/**/*.png',recursive=True)}
m=pd.read_csv(f'{D}/raw/metadata.csv')
def f(n):
    im=cv2.imread(paths[n]); h,w=im.shape[:2]; s=min(h,w)
    y,x=(h-s)//2,(w-s)//2; im=cv2.resize(im[y:y+s,x:x+s],(256,256),interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'{D}/img256/{n}',im); return n,h,w
with ProcessPoolExecutor(6) as ex: r=list(ex.map(f,m.img_id,chunksize=16))
m['orig_h']=[x[1] for x in r]; m['orig_w']=[x[2] for x in r]
m.to_csv(f'{D}/metadata_with_size.csv',index=False); print(len(r))
