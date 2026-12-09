import os
from pathlib import Path
import hashlib,json
from math import ceil
ROOT=Path(__file__).resolve().parents[1]
RAW=Path(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], ''))
G=Path(os.path.join(os.environ['MORPHO_PROJECT_ARCHIVE'], ''))
TEN=G/'十物种少样本自动标注_20261121'
ARCH=RAW/'results/e3/pilot'
BASE=Path(os.path.join(os.environ['MORPHO_OTHER_INPUTS'], '植物斑块论文_定稿补充实验_20261125'))
DATA=G/'dataset'
GLF=TEN/'GLF-PA标注下游验证/自动标注'
SPLIT=TEN/'GLF-PA标注下游验证/划分/split.json'
META=RAW/'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv'
HIST=RAW/'thesis/最终润色_20261125/源件/既有源/数据/底表'
PILOT=['狐尾藻','飞机草','刺萼龙葵','加拿大一枝黄花']
BUDGET=[0,5,10,15,20,30]
TARGET=[85,90,95]
ARMS={'随机选择':'uniform_random','预测熵':'entropy_diverse','全图与局部分歧':'gl_disagreement_diverse','区域风险':'risk_diverse'}
SEED=2026112303
# The original random queue plus 31 independent, predetermined exploitation orders.
REPS=32
OUT=ROOT/'数据';FIG=ROOT/'图件';DOC=ROOT/'文稿'
for f in [OUT,FIG,DOC]:f.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def fixed(role):return read(RAW/'manifests/fixed'/({'训练':'pilot_fixed_student714','开发':'pilot_fixed_dev116'}[role]+'.json'))['by_species']
def nchoose(n,b):return (n*b+99)//100
