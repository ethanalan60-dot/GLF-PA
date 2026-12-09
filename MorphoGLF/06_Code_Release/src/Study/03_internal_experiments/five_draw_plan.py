from pathlib import Path
import math, json, hashlib, csv
here=Path(__file__).resolve().parent
acq=here.parents[1]/'十物种自主研发_20261201/acquisition'
roster=json.loads((acq/'rosters.json').read_bytes())['species']
with (acq/'multiseed/nominal_model_bindings.csv').open(encoding='utf-8-sig',newline='') as f:bindings=list(csv.DictReader(f))
def perm(ids,salt):return sorted(ids,key=lambda i:hashlib.sha256(f'{salt}|{i}'.encode()).digest())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
tasks=[]
for seed in [731,17,42]:
 for salt in [1729,2718,3141,4709,5827]:
  for sp,rec in roster.items():
   old={a['salt']:a for a in rec['draws']}
   pool=sorted(perm(rec['eligible'],f'availability-{salt}')[:max(16,math.floor(.8*len(rec['eligible'])))])
   rank=perm(pool,f'random-{salt}')[:16]
   if salt in old: assert pool==old[salt]['available'] and rank==old[salt]['rank16']['random']
   for k in [4,8,16]:
    b=[r for r in bindings if r['species']==sp and int(r['K'])==k and r['arm']=='random' and int(r['optimizer_seed'])==seed and int(r['salt'])==salt]
    ck=None;digest=None
    if b:
     assert len(b)==1;ck=acq/('fits' if seed==731 else 'multiseed/fits')/b[0]['head_key']/'head.pt';digest=b[0]['head_sha'];assert ck.is_file()
    tasks.append(dict(species=sp,K=k,salt=salt,seed=seed,ids=sorted(rank[:k]),dev=rec['dev'],archive=str(ck) if ck else None,sha256=digest))
doc=dict(description='Paired 5 support draws (3 archived and 2 fresh) × 3 optimizer seeds, 10 species, 3 budgets. Supports are nested and draws can overlap. All heads match the published 800-step recipe. Same frozen historical multi-view readout per species and K for both arms. Exposed development data only. Candidate rules fixed after the three-species screen. Primary endpoint: pooled per-species IoU averaged equally within draw and seed and then across draws and seeds; each budget reported. Test labels are unavailable to selection/inference. Compare signed bias and coverage MAE, positive and negative changes, whole-patch misses. Upper bound of 180 new trained heads and 270 reused.',candidate='agreement_memory',method_sha=sha(here.parent/'02_methods/refine.py'),roster_sha=sha(acq/'rosters.json'),tasks=tasks)
path=here/'five_draw_plan.json'
data=json.dumps(doc,ensure_ascii=False,indent=2).encode()
if path.exists():assert path.read_bytes()==data
else:path.write_bytes(data)
print(len(tasks),sum(t['archive'] is not None for t in tasks),sha(path))

