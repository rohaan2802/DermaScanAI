from common import *
import time; t=time.time(); f=features('efficientnet_b0.ra_in1k','none'); m=meta()
y,P=cv_eval(f,m,C=0.1); print(metrics(y,P), time.time()-t)
