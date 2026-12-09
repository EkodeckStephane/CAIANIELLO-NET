"""Recreate exactly the reference-only data needed by the archived trajectory audit.
Uses the same deterministic fixtures and engine; control arrays are not needed.
Run in a clean working copy after compiling experiments/engine.so.
"""
import json, itertools, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import production as p
import structured as st

def one(arg):
    kind,k=arg
    key=p.fixture(kind+'-key',k)
    m=np.frombuffer(p.fixture('sac-messages',k,128*64),np.uint8).reshape(128,64) if kind=='sac' else st.messages(k)
    x=p.bitslice(m); s=p.schedule(key); base=p.evaluate(key,s,x,0)
    hd=np.empty((1,3,512,128),np.uint16)
    for bit in range(512):
        xx=x.copy(); xx[:,bit]^=np.uint64(0xffffffffffffffff)
        d=p.evaluate(key,s,xx,0)^base
        hd[0,:,bit]=np.unpackbits(p.unslice(d),axis=-1).sum(-1)
    np.savez_compressed(p.OUT/f'{kind}_{k:02}.npz',hamming=hd)
    (p.OUT/f'{kind}_{k:02}.json').write_text(json.dumps(dict(key=key.hex(),messages_sha256=hashlib.sha256(m).hexdigest())))
    print(kind,k,flush=True)

if __name__=='__main__':
    for kind,k in itertools.product(('sac','structured'),range(16)):
        if (p.OUT/f'{kind}_{k:02}.npz').exists() or (p.OUT/f'{kind}_{k:02}.json').exists():
            raise FileExistsError('Use a clean generated/ directory for this shortcut, or run q04.py old on existing full cohorts.')
    with ProcessPoolExecutor(4) as e:
        list(e.map(one,itertools.product(('sac','structured'),range(16))))
