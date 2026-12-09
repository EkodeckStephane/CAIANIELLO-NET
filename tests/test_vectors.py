import sys,json,hashlib,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dseed import schedule,trace,compress,transition,reverse_transition,S,INV
class TestDSeed(unittest.TestCase):
 def test_vectors(self):
  rows=json.loads((ROOT/'tests/vectors.json').read_text()); cache={}
  for v in rows:
   key=bytes.fromhex(v['key']); msg=bytes.fromhex(v['message'])
   if key not in cache: cache[key]=schedule(key)
   sc=cache[key];self.assertEqual(hashlib.sha256(sc.encode()).hexdigest(),v['schedule_sha256']);self.assertEqual({str(r):d.hex() for r,d in trace(msg,sc,24).items()},v['outputs'])
 def test_batch(self):
  import numpy as np
  from dseed_batch import batch
  rows=json.loads((ROOT/'tests/vectors.json').read_text()); keys=sorted({v['key'] for v in rows})
  for k in keys:
   group=[v for v in rows if v['key']==k];sc=schedule(bytes.fromhex(k)); out=batch(np.array([list(bytes.fromhex(v['message'])) for v in group],np.uint8),sc,24)
   for j,v in enumerate(group):
    for r,d in v['outputs'].items():self.assertEqual(out[int(r)][j].tobytes().hex(),d)
 def test_input_validation(self):
  for v in (b'',bytes(63),bytes(65),'0'*64,bytearray(64)):
   with self.assertRaises(ValueError):schedule(v)
  sc=schedule(bytes(64))
  for r in (0,25,True,1.5):
   with self.assertRaises(ValueError):trace(bytes(64),sc,r)
  with self.assertRaises(ValueError):trace(bytes(63),sc)
 def test_transition(self):
  self.assertEqual(sorted(S),list(range(256)));self.assertTrue(all(INV[S[i]]==i for i in range(256)))
  import random
  rng=random.Random(202612070202)
  for _ in range(4096):
   s=tuple(rng.getrandbits(64) for _ in range(8));self.assertEqual(reverse_transition(transition(s)),s);self.assertEqual(transition(reverse_transition(s)),s)
if __name__=='__main__':unittest.main()
