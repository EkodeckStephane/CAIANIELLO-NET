"""Verify numerical reproducibility of the NIST flag expectation.
Counts must agree exactly; floating-point expectations and tails use absolute tolerance 1e-12.
Preserve the original frozen S2 JSON after verification; print all deviations.
"""
import json, math, shutil
from pathlib import Path
r=Path(__file__).resolve().parents[1]
p=r/'generated/targeted/nist_expectation.json'
f=r/'results/targeted/nist_expectation.json'
actual=json.loads(p.read_text())
expected=json.loads(f.read_text())
assert actual.keys()==expected.keys()
for group,ref in expected.items():
    assert actual[group].keys()==ref.keys()
    for k,v in ref.items():
        x=actual[group][k]
        print(group,k,'frozen=',v,'replayed=',x,'delta=',x-v)
        if isinstance(v,int):
            assert x==v
        else:
            assert math.isclose(x,v,rel_tol=0,abs_tol=1e-12)
shutil.copyfile(p,p.with_name('nist_expectation_replayed.json'))
shutil.copyfile(f,p)
