"""Describe the relative value of fine detail and canopy context by support foreground geometry."""
from pathlib import Path
import numpy as np,pandas as pd,json
p=Path(__file__).resolve().parent
def run():
 files=list((p/'shared_draw').rglob('result.json'))
 if len(files)!=116:raise RuntimeError('Full set of 116 fixed development tiles is needed')
 arms=['shared_near','fine_boundary','fine','shared_combined','shared_anchor']
 d=pd.DataFrame([s for path in files for s in json.loads(path.read_bytes())['rows'] if s['arm'] in arms and s['endpoint']=='native'])
 assert d.id.nunique()==116 and d.species.nunique()==10
 key=['species','K','draw','seed','arm'];g=d.groupby(key)
 c=g[['tp','fp','fn']].sum();c['IoU']=100*c.tp/(c.tp+c.fp+c.fn);c['support_edge_fraction']=g.actual_shape.mean()
 a=c.IoU.unstack();a['support_edge_fraction']=c.support_edge_fraction.groupby(key[:-1]).mean()
 a['edge_minus_canopy_pp']=a.fine_boundary-a.shared_near
 a['combined_minus_canopy_pp']=a.shared_combined-a.shared_near
 a['combined_minus_fine_pp']=a.shared_combined-a.fine_boundary
 out=p/'morphology';out.mkdir(exist_ok=True)
 a.to_csv(out/'per_condition.csv');s=a.groupby(level='species').mean()
 s['cohort']='Domestic UAV survey';s['supports_and_seeds']=45
 outwg=p.parent/'04_external_experiments/weedsgalore'
 wg=pd.read_csv(outwg/'shared/by_draw.csv')
 if not wg.empty:
  sub=wg[(wg.training=='five')&wg.arm.isin(['shared_near','shared_combined'])]
  base=sub.pivot(index=['K','seed'],columns='arm',values='IoU')
  boundary=pd.read_csv(outwg/'fine_boundary/by_draw.csv').query("training=='five' and method=='boundary_transfer'").set_index(['K','seed']).IoU
  base['fine_boundary']=boundary;base['support_edge_fraction']=pd.read_csv(outwg/'unified_fine/per_tile.csv').query("training=='five'").groupby(['K','seed']).share.mean()
  assert len(base)==9 and not base.isna().any().any()
  base['edge_minus_canopy_pp']=base.fine_boundary-base.shared_near;base['combined_minus_canopy_pp']=base.shared_combined-base.shared_near
  base['combined_minus_fine_pp']=base.shared_combined-base.fine_boundary
  b=base.mean();b['cohort']='WeedsGalore validation';b['supports_and_seeds']=9
  s.loc['Maize-field weed union',b.index]=b.values
 s.to_csv(out/'by_taxon.csv')
 domestic=s[s.cohort=='Domestic UAV survey']
 rho=domestic[['support_edge_fraction','edge_minus_canopy_pp']].corr(method='spearman').iloc[0,1]
 (out/'definition.json').write_text(json.dumps(dict(unit='One species mean across 5 support lists x 3 budgets x 3 head seeds. Relative fine-window effect: fine_boundary IoU minus shared_near IoU. No query labels used for support morphology.',n_taxa=len(domestic),spearman_by_species=float(rho),note='Descriptive correlation among fixed taxa, not an independent field sample; external group kept separate.'),indent=2),'utf8')
 print(s[['support_edge_fraction','edge_minus_canopy_pp','combined_minus_canopy_pp','combined_minus_fine_pp']].round(2).to_string())
if __name__=='__main__':run()

