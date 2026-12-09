import json
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'generated';rows=json.loads((O/'merge_traces.json').read_text());checks=0
for x in rows:
 h=x['equal_halves'];y=x['equal_y'];pred=[False]*4+[bool(h[i-4] and all(y[i-3:i+1])) for i in range(4,24)]
 assert next((i+1 for i,v in enumerate(pred) if v),0)==x['first_merge'];checks+=24
print(len(rows),checks)
