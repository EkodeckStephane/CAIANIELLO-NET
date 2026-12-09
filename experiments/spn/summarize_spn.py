import numpy as np, json
from pathlib import Path
P=Path(__file__).resolve().parent
for prefix in ('spn','key_spn'):
 data=[np.load(P/f'{prefix}_{i:02}.npz') for i in range(16)]
 out={}
 for i,m in enumerate(('full','no_feedback')):
  c=np.stack([d['counts'][i] for d in data]); h=np.stack([d['hamming'][i] for d in data]);out[m]=dict(mean=float(h.mean()/256),per_key_mae=float(abs(c/128-.5).mean()),pooled_mae=float(abs(c.mean(0)/128-.5).mean()),min=int(h.min()),max=int(h.max()),low64=int((h<=64).sum()),zero=int((h==0).sum()))
 (P/f'{prefix}_reproduced.json').write_text(json.dumps(out,indent=2))
 print(prefix,out)
