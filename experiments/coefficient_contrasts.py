"""Paired descriptive bootstrap for coefficients 3 and 5 using the frozen S2 rows."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
rows=json.loads((ROOT/'results/targeted/temporal_rows.json').read_text())
rng=np.random.default_rng(20261209095); draw=rng.integers(0,16,(100000,16)); paired=[]
for read in ('base','history'):
 for r in (2,4,6,8,12):
  for f in ('mae','mixed_mae','fourth_mae'):
   z=np.array([100*(np.mean([x[f] for x in rows if x['a']==3 and x['key']==k and x['readout']==read and x['round']==r])-np.mean([x[f] for x in rows if x['a']==5 and x['key']==k and x['readout']==read and x['round']==r])) for k in range(16)])
   paired.append(dict(readout=read,round=r,metric=f,mean=float(z.mean()),ci=np.quantile(z[draw].mean(1),[.025,.975]).tolist()))
out=ROOT/'generated/final_diagnostics';out.mkdir(parents=True,exist_ok=True);(out/'coefficient_contrasts.json').write_text(json.dumps(paired,indent=2)+'\n')
