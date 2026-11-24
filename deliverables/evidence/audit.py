from pathlib import Path
import sys, json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import margin

def save(name, frame):
    frame.to_csv(DEST / (name + '.csv'), index=False, float_format='%.8f')

s = pd.read_parquet(OUT/'scores.parquet')
bt = pd.read_parquet(OUT/'backtest.parquet')
p = pd.read_parquet(OUT/'panel.parquet')
pr = pd.read_parquet(OUT/'margin_projection.parquet')
r = pd.read_parquet(OUT/'margin_realised.parquet')
lines = pd.read_parquet(OUT/'margin_lines.parquet')
meta = json.loads((OUT/'margin_meta.json').read_text())
save('selected', pd.read_parquet(OUT/'selected_models.parquet'))
save('skill_grid', s.groupby(['period','kind','horizon','model']).agg(skill=('Skill %','mean'),mape=('MAPE %','mean'),naive=('MAPE naive %','mean'),n=('n','sum'),coverage=('Coverage 80 %','mean')).reset_index())
save('material_scores',s[s.model.isin(['Naive','Chronos-2 + EU producers','Ensemble + futures','Chronos-2 + drivers'])])
save('histories',pd.DataFrame([{'target':k,'first':p[k].first_valid_index(),'last':p[k].last_valid_index(),'n':p[k].notna().sum()} for k in margin.MARKET_SERIES]))
save('cost_exposures', lines.groupby(['product','series'],as_index=False).agg(mass=('mass_kg_total','sum'),base_eur=('base_eur','sum')))
save('prices',pd.read_parquet(OUT/'margin_price.parquet').reset_index())
cost = pd.read_parquet(OUT/'margin_cost.parquet')
save('cost_yearly', cost.assign(year=cost.index.year).groupby(['product','growth','year'],as_index=False).agg(cost=('total','mean')))

rows=[]
for approach,goal in [('cost_parity',.82),('green_convergence',.77)]:
    for model in ['Naive','Ensemble + futures','Chronos-2 + EU producers']:
        for mode in ['cost_projected','cost_projected_p90_cu','cost_projected_qtr']:
            cmp = margin.compare(r,pr,goal=goal,model=model,cost_col=mode,airset_approach=approach)
            cmp=cmp[cmp.growth=='inflation']
            cmp.to_csv(DEST/f'comparison_{approach}_{model.replace(" ","_").replace("+","plus")}_{mode}.csv',index=False)
            cy=margin.compare_yearly(cmp)
            cy['approach']=approach; cy['goal']=goal; cy['model']=model; cy['mode']=mode
            rows.append(cy)
save('margin_comparisons',pd.concat(rows,ignore_index=True))

# Skill of total cost forecasts against the same naive-cost machinery.
keys=['product','growth','sold','horizon']
naive=pr[pr.model=='Naive'][keys+['cost_projected']].rename(columns={'cost_projected':'naive_cost'})
c=pr.merge(r[keys+['cost']],on=keys).merge(naive,on=keys)
c=c[c.growth=='inflation'].copy()
c['ape']=(c.cost_projected/c.cost-1).abs()*100
c['ape_naive']=(c.naive_cost/c.cost-1).abs()*100
for group in ['All','Validation delivery before 2026','Delivery 2026']:
    q=c if group=='All' else c[c.sold+pd.to_timedelta(0,unit='d')>=pd.Timestamp('1900-01-01')]
    if group=='Validation delivery before 2026': q=q[[t+pd.DateOffset(months=int(h))<pd.Timestamp('2026-01-01') for t,h in zip(q.sold,q.horizon)]]
    if group=='Delivery 2026': q=q[[t+pd.DateOffset(months=int(h))>=pd.Timestamp('2026-01-01') for t,h in zip(q.sold,q.horizon)]]
    tab=q.groupby(['product','model','horizon'],as_index=False).agg(n=('ape','size'),mape=('ape','mean'),naive_mape=('ape_naive','mean'))
    tab['skill']=100*(1-tab.mape/tab.naive_mape)
    tab['sample']=group
    save('cost_skill_'+group.split()[0],tab)

# Forecast values are stamped by series-specific origins.
f=pd.read_parquet(OUT/'forecasts.parquet')
save('live',f[f.model.isin(['Naive','Chronos-2 + EU producers','Ensemble + futures'])])
print('SAVED', DEST)
print('SELECTED\n',pd.read_parquet(OUT/'selected_models.parquet').round(4).to_string(index=False))
print('SHAPES', {f.stem:pd.read_parquet(f).shape for f in OUT.glob('*.parquet')})
print('MODELS',sorted(bt.model.unique()))
print('BT DUPLICATES',bt.duplicated(['target','origin','horizon','kind','model']).sum())
