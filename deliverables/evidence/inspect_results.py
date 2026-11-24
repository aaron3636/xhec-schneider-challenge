from pathlib import Path
import pandas as pd
P=Path(__file__).parent
pd.set_option('display.width',220,'display.max_columns',25,'display.precision',4)
def show(label,df):
 print('\n'+label+'\n'+df.to_string(index=False))
s=pd.read_csv(P/'material_scores.csv')
show('SELECTED',pd.read_csv(P/'selected.csv'))
g=pd.read_csv(P/'skill_grid.csv')
show('VALIDATION GRID',g[(g.period=='Validation 2015+') & ((g.kind=='month') | (g.horizon==3))][['kind','horizon','model','skill','mape','coverage','n']])
show('MATERIAL 3M MONTH',s[(s.period=='Validation 2015+')&(s.kind=='month')&(s.horizon==3)&(s.model!='Naive')][['target','model','n','MAPE %','MAPE naive %','Skill %','DM p-value','Coverage 80 %']])
show('MATERIAL QUARTER',s[(s.period=='Validation 2015+')&(s.kind=='quarter')&(s.horizon==3)&(s.model=='Ensemble + futures')])
m=pd.read_csv(P/'margin_comparisons.csv')
show('MARGIN DEFAULT',m[(m.year=='All')&(m.model=='Ensemble + futures')&(m['mode']=='cost_projected')])
cs=pd.read_csv(P/'cost_skill_All.csv')
show('COST SKILL',cs[cs.model.isin(['Naive','Ensemble + futures','Chronos-2 + EU producers'])])
show('EXPOSURES',pd.read_csv(P/'cost_exposures.csv'))
show('PRICES',pd.read_csv(P/'prices.csv'))
show('HISTORIES',pd.read_csv(P/'histories.csv'))
