from pathlib import Path
import numpy as np, hashlib,json,sys
P=Path(__file__).resolve().parents[1];expected=json.loads((P/'results/array_digests.json').read_text());checked=0;missing=[];fail=[]
for name,fields in expected.items():
 paths=[P/'generated'/name,P/'experiments/spn'/name]
 p=next((x for x in paths if x.is_file()),None)
 if p is None:missing.append(name);continue
 with np.load(p,allow_pickle=False) as data:
  for k,m in fields.items():
   a=data[k];ok=list(a.shape)==m['shape'] and str(a.dtype)==m['dtype'] and hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==m['sha256'];checked+=1
   if not ok:fail.append((name,k))
print('checked arrays:',checked,'missing archives:',missing,'mismatches:',fail)
if fail or ('--require-all' in sys.argv and missing):sys.exit(1)
