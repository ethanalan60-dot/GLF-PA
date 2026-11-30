from pathlib import Path
import pandas as pd
W=Path(__file__).resolve().parent
base=pd.read_csv(W.parent/'视野与阈值调参/chosen_on_other_nine.csv')
one=pd.read_csv(W.parent/'引导滤波与分歧融合/selection.csv')
s=base.merge(one[['K','family','held','choice']],left_on=['K','family','held_species'],right_on=['K','family','held'],validate='one_to_one')
s.wi=s.wi*100+s.choice
assert len(s)==60
s.to_csv(W/'inherited.csv',index=False,encoding='utf-8-sig')
