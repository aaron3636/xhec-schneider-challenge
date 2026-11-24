from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from streamlit.testing.v1 import AppTest
at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
out={'exceptions':[str(x.value) for x in at.exception],
     'metrics':[{'label':x.label,'value':x.value,'delta':x.delta} for x in at.metric],
     'widgets':[{'type':typ,'label':x.label,'value':x.value} for typ in ['selectbox','radio','slider'] for x in getattr(at,typ)],
     'captions':[x.value for x in at.caption]}
(Path(__file__).parent/'app_snapshot.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='captions'},indent=2,ensure_ascii=True,default=str))
