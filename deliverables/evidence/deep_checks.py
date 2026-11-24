from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
P=Path(__file__).parent; R=P.parents[1]
sys.path.insert(0,str(R))
from evaluate import dm_test
def show(label,x): print('\n'+label+'\n'+x.to_string(index=False))
m=pd.read_csv(P/'margin_comparisons.csv')
show('NAIVE MARGIN VS ENSEMBLE',m[(m.year=='All')&(m.approach=='cost_parity')&(m['mode']=='cost_projected')][['product','model','horizon','improvement','price_ml','abs_gap_to_goal_pp']])
show('2021 AND 2026 PRICE SCENARIO',m[(m.year.isin(['2020','2021','2026']))&(m.approach=='cost_parity')&(m['mode']=='cost_projected')&(m.model=='Ensemble + futures')][['product','year','horizon','n','improvement','gap_to_goal_pp']])
show('P90 EFFECT',m[(m.year=='All')&(m.approach=='cost_parity')&(m.model=='Ensemble + futures')][['product','horizon','mode','improvement','abs_gap_to_goal_pp','min_margin_ml_pct']])
for name in ['Validation','Delivery']:
 c=pd.read_csv(P/f'cost_skill_{name}.csv')
 show('COST SKILL '+name,c[c.model.isin(['Naive','Ensemble + futures'])])

for prod in ['RM6_NE_IQI_433520','RMAirSeT IIQ 24kV IEC']:
 a=pd.read_csv(P/'comparison_cost_parity_Ensemble_plus_futures_cost_projected.csv',parse_dates=['sold'])
 b=pd.read_csv(P/'comparison_cost_parity_Naive_cost_projected.csv',parse_dates=['sold'])
 a=a[a['product']==prod];b=b[b['product']==prod]
 for h in [3,6,9]:
  x=a[a.horizon==h];y=b[b.horizon==h]
  d=x.merge(y,on=['sold','horizon','product'],suffixes=('_m','_n'))
  em=(d.cost_projected_m/d.cost_m-1).abs()*100;en=(d.cost_projected_n/d.cost_n-1).abs()*100
  print('COST_DM',prod,h,dm_test(em.to_numpy(),en.to_numpy(),h),'worst',x.loc[x.margin_ml_pct.idxmin(),['sold','margin_ml_pct','projection_error_pct']].to_dict())

s=pd.read_csv(P/'material_scores.csv')
show('LONG HORIZONS',s[(s.period=='Validation 2015+')&(s.kind=='month')&(s.model=='Chronos-2 + EU producers')][['target','horizon','Skill %','DM p-value']])
show('RECENT VALIDATION',s[(s.period=='Validation 2021+')&(s.kind=='quarter')&(s.horizon==3)&(s.model=='Ensemble + futures')][['target','n','Skill %','DM p-value']])
live=pd.read_csv(P/'live.csv')
show('QUARTER LIVE',live[(live.model=='Ensemble + futures')&(live.kind=='quarter')&(live.horizon==3)][['target','origin','target_month','price0','pred_price','lo_price','hi_price']])

bt=pd.read_parquet(R/'outputs/backtest.parquet')
bt=bt[(bt.origin>='2025-01-01')&bt.actual.notna()].copy()
bt['ape']=(np.exp(bt.pred-bt.actual)-1).abs()*100
nv=bt[bt.model=='Naive'].set_index(['target','origin','horizon','kind']).ape.rename('nv')
bt=bt.join(nv,on=['target','origin','horizon','kind'])
recent=bt.groupby(['model','horizon','kind','target']).agg(a=('ape','mean'),n=('nv','mean'))
recent['skill']=100*(1-recent.a/recent.n)
print('ORIGINS FROM 2025\n',recent.loc[['Chronos-2 + EU producers','Ensemble + futures']].groupby(['model','horizon','kind']).skill.mean())

import openpyxl
root=R.parent
for fname in ['RM_Prices_XHEC_Challenge_v1.xlsx','RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx','Epoxy for student.xlsx']:
 wb=openpyxl.load_workbook(root/fname,read_only=True,data_only=True)
 print('\nWORKBOOK',fname,[(w.title,w.max_row,w.max_column) for w in wb])
 for w in wb:
  if w.title in ['BOM_Materials','README','Readme','Notes','Methodology','Assumptions','Sources']:
   for row in w.iter_rows(values_only=True):
    vals=[str(c) for c in row if c is not None]
    if vals: print(' | '.join(vals))
