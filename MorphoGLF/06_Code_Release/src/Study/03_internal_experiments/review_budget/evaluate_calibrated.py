from pathlib import Path
import time,sys
import pandas as pd
from evaluate import run,out
b=pd.read_csv(out/'bindings.csv');keys=set(b.loc[b.arm=='kcenter','head_key'])
while True:
 done={p.parent.name for p in (out/'evaluations_calibrated').glob('*/result.csv.gz')}
 if done==keys:break
 ready={p.parent.name for p in (out/'calibrated').glob('*/finished.json')}
 if ready-done:run('calibrated')
 else:
  log=(out/'calibration_v2.log').read_text('utf-8-sig',errors='replace') if (out/'calibration_v2.log').exists() else ''
  if 'Traceback (most recent call last)' in log:raise RuntimeError('Calibration worker failed; see calibration_v2.log')
  time.sleep(8)
print(len(keys),'calibrated heads checked')

