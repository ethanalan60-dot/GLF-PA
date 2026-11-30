from pathlib import Path
import hashlib,json,csv,sys
ROOT=Path(__file__).resolve().parent
EXP=ROOT.parent/'students';DATA=ROOT.parents[1]/'dataset'
OLD=EXP/'training';SP='狐尾藻';MODEL='UNet-R34';RUN=ROOT/'runs';RUN.mkdir(exist_ok=True);SEEDS=(17,42,731)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def get(p):return json.loads(Path(p).read_bytes())
def put(p,z):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False),'utf8');tmp.replace(p)
def read_csv(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
INDEX={r['id']:r for r in read_csv(DATA/'manifest.csv')}
SPLIT=EXP/'划分/split.json';PART=get(SPLIT)[SP]
def oldrun(group,seed):return OLD/'模型'/str(seed)/MODEL/SP/'K16'/('human' if group=='A' else 'glf')
def runpath(group,seed):return oldrun(group,seed) if group in 'AD' else RUN/'新训练'/group/str(seed)
def labelpath(group,id):
 if group=='A':return DATA/INDEX[id]['mask']
 return EXP/'自动标注'/SP/('K'+str({'B':4,'C':8,'D':16}[group]))/(id+'.png')
def binds(group,ids):
 return hashlib.sha256(''.join(i+sha(labelpath(group,i)) for i in ids).encode()).hexdigest()
