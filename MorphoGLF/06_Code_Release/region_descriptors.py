"""Native core descriptors used in the domestic study (see src/Study)."""
import numpy as np

def descriptors(prob,other,mask,valid,area,i):
 rows=[]
 for y in range(0,valid.shape[0],256):
  for x in range(0,valid.shape[1],256):
   sl=np.s_[y:y+256,x:x+256];v=valid[sl];n=int(v.sum())
   if n<.95*65536:continue
   p=prob[sl][v].astype(np.float64).clip(1e-10,1-1e-10);m=mask[sl][v]
   rows.append(dict(tile=i,x=x,y=y,valid=n,area=n*area,entropy=float((-p*np.log2(p)-(1-p)*np.log2(1-p)).mean()),view_difference=float(other[sl][v].mean()),signed=float((m-p).sum()*area),uncertainty=float(np.where(m,1-p,p).sum()*area)))
 return rows
