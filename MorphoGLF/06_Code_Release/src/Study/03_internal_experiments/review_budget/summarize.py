from pathlib import Path
import pandas as pd,numpy as np,json
out=Path(__file__).resolve().parent
bind=pd.read_csv(out/'bindings.csv')[['head_key','arm','salt','optimizer_seed']].rename(columns={'head_key':'head','arm':'selection'})
def load(variant):
 folder=out/variant;files=list(folder.glob('*/result.csv.gz'))
 if not files:return pd.DataFrame()
 return pd.concat([pd.read_csv(x) for x in files],ignore_index=True).merge(bind,on='head',validate='m:m')
def summarize():
 base=load('evaluations');cal=load('evaluations_calibrated');occ=load('evaluations_occurrence');fine=load('evaluations_fourteen');shared=load('evaluations_fourteen_shared');conditional=load('evaluations_fourteen_conditional')
 configs=[('A','base','random','whole','random'),('B','base','random','aligned','entropy'),('C','base','kcenter','aligned','entropy'),('D','cal','kcenter','glf','calibrated risk'),('E1','cal','kcenter','agreement','calibrated area'),
 ('G','base','kcenter','glf','entropy'),('H','cal','kcenter','agreement','entropy'),('I','cal','kcenter','glf','calibrated area'),('J','cal','kcenter','agreement','calibrated risk'),('K','base','random','glf','entropy'),('L','base','kcenter','glf','random'),('M','base','kcenter','glf','signed area'),('N','base','kcenter','glf','disagreement'),('O','cal','kcenter','glf','diverse entropy'),('P','cal','kcenter','glf','diverse disagreement'),('Q','cal','kcenter','glf','stratified random')]
 allrows=[]
 configs.extend([('E2','occ','kcenter','agreement','isolated proposals'),
                 ('E3','occ','kcenter','agreement','alternating proposals and error'),
                 ('R','occ','kcenter','glf','isolated proposals'),
                 ('S','occ','kcenter','glf','alternating proposals and error')])
 for prefix,method in [('U','combined'),('V','fine'),('W','fine_boundary'),('X','equal14')]:
  for tag,policy_name in [('1','entropy'),('2','isolated proposals'),('3','reserved entropy'),('4','disagreement'),('5','random')]:
   configs.append((prefix+tag,'fine','kcenter',method,policy_name))
 for prefix,method in [('Y','shared_combined'),('T','shared_anchor'),('Z','shared_near'),('F','shared_edge_scale')]:
  for tag,policy_name in [('1','entropy'),('2','isolated proposals'),('3','reserved entropy'),('4','disagreement'),('5','random')]:
   configs.append((prefix+tag,'shared','kcenter',method,policy_name))
 for prefix,method in [('LC','spatial_conditional'),('LS','simple_conditional'),('LT','thin_conditional'),('LR','ridge')]:
  for tag,policy_name in [('1','entropy'),('2','isolated proposals'),('3','reserved entropy'),('4','disagreement'),('5','random')]:
   configs.append((prefix+tag,'conditional','kcenter',method,policy_name))
 for label,group,selection,readout,policy in configs:
  raw={'base':base,'cal':cal,'occ':occ,'fine':fine,'shared':shared,'conditional':conditional}[group]
  if raw.empty:continue
  # The same archived head can bind more than one nominal pool. Each matched pool is preserved.
  take=raw[(raw.selection==selection)&(raw.readout==readout)&(raw.policy==policy)].copy()
  take['pipeline']=label;allrows.append(take)
 d=pd.concat(allrows,ignore_index=True);d.to_csv(out/'pipeline_species.csv.gz',index=False)
 rows=[]
 keys=['pipeline','selection','readout','policy','K','salt','optimizer_seed','rep','endpoint','level']
 for index,t in d.groupby(keys):
  if len(t)!=4:continue
  row=dict(zip(keys,index));row.update(tiles=int(t.tiles.sum()),all_species_attain=bool(t.attainable.all()),eligible_species=int(t.attainable.sum()),support_area_m2=t.initial_support_area_m2.sum())
  assert row['tiles']==44 and t.species.nunique()==4
  if row['all_species_attain']:
   row.update(regions=t.regions.sum(),review_m2=t.review_m2.sum(),visits=t.visits.sum(),macro_IoU=t.pooled_IoU.mean(),mae_m2=np.average(t.tile_mae_m2,weights=t.tiles),cover_error_pp=np.average(t.coverage_mae_pp,weights=t.tiles),rmse_m2=np.sqrt(np.average(t.rmse_m2**2,weights=t.tiles)),recovered=t.recovered_half.sum(),original_missed=t.missed_components.sum())
  rows.append(row)
 a=pd.DataFrame(rows);a.to_csv(out/'pipeline_by_pool_order.csv.gz',index=False)
 k=[i for i in keys if i!='rep']
 met=['regions','review_m2','visits','macro_IoU','mae_m2','cover_error_pp','rmse_m2','support_area_m2','recovered','original_missed']
 b=a.groupby(k)[met+['all_species_attain']].mean();b['repetitions']=a.groupby(k).size()
 # Aggregate only complete pools and random repetitions at a threshold.
 b.loc[b.all_species_attain<1,[n for n in met if n!='support_area_m2']]=np.nan
 b=b.reset_index();b.to_csv(out/'pipeline_by_pool.csv',index=False)
 g=[i for i in k if i!='salt'];c=b.groupby(g)[met].mean();c['available_pools']=b.groupby(g).size()
 c['attained_pools']=b.groupby(g).all_species_attain.apply(lambda s:int((s==1).sum()))
 c.loc[c.attained_pools!=3,[n for n in met if n!='support_area_m2']]=np.nan
 c.reset_index().to_csv(out/'pipeline_means.csv',index=False)
 print(c.reset_index().query("endpoint=='pooled' and level==90 and pipeline in ['A','B','C','D','E1']").loc[:,['pipeline','K','available_pools','regions','review_m2','mae_m2']].to_string(index=False))
if __name__=='__main__':summarize()

