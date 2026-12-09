"""Reproduce the published LC1, LC2 and LC3 region priorities for a single task."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd

def order_regions(scores,policy,species,prior=None):
    s=scores.sort_values(['tile','y','x']).reset_index(drop=True).copy()
    if s.duplicated(['tile','y','x']).any() or s.entropy.isna().any():raise ValueError('Expected one scored row per native core.')
    keys=['tile','y','x']
    if policy=='LC1':
        ties=[int.from_bytes(hashlib.sha256(f'tie{species}|{r.tile}|{r.y}|{r.x}'.encode()).digest()[:8],'little') for r in s.itertuples()]
        order=np.lexsort((np.asarray(ties,dtype=np.uint64),-s.entropy.to_numpy()))
    else:
        if prior is None:raise ValueError('LC2 and LC3 require the original calibrated order.')
        prior=prior.sort_values('rank').region_index.tolist()
        if sorted(prior)!=list(range(len(s))):raise ValueError('Invalid calibrated permutation.')
        cols=['proposal','entropy'] if policy=='LC2' else ['entropy']
        if s[cols].isna().any().any():raise ValueError('Undefined region scores.')
        ranked=s.sort_values(cols+keys,ascending=[False]*len(cols)+[True]*len(keys)).index.tolist()
        reserved=prior[4::5];held=set(reserved);eligible=iter(i for i in ranked if i not in held)
        order=[reserved[(rank//5)-1] if rank%5==0 else next(eligible) for rank in range(1,len(s)+1)]
    s['region_index']=s.index
    result=s.iloc[order].copy();result.insert(0,'rank',range(1,len(result)+1));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,required=True,help='One task/readout. Required: tile, y, x, entropy; LC2 also needs proposal.')
    p.add_argument('--prior',type=Path,help='Calibrated order for the same task; columns rank, region_index.')
    p.add_argument('--policy',choices=['LC1','LC2','LC3'],required=True)
    p.add_argument('--species',required=True,help='Original task identifier used to break tied LC1 scores.')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    order_regions(pd.read_csv(a.scores),a.policy,a.species,pd.read_csv(a.prior) if a.prior else None).to_csv(a.output,index=False)
