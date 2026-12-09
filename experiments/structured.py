import production as p
import numpy as np, hashlib as H, json,time
from concurrent.futures import ProcessPoolExecutor

def messages(i):
 half=np.frombuffer(p.fixture('structured-halves',i,64*32),np.uint8).reshape(64,32)
 a=np.concatenate([half[:32],half[:32]],axis=1);b=np.concatenate([half[32:],half[32:]^255],axis=1)
 perm=np.argsort(np.frombuffer(p.fixture('structured-sparse-order',i,512*8),dtype='>u8'),kind='stable');z=np.zeros((64,512),np.uint8);z[np.arange(32),perm[:32]]=1;z[32+np.arange(32),perm[32:64]]=1;z[32+np.arange(32),perm[64:96]]=1;m=np.concatenate([a,b,np.packbits(z,axis=1)]);assert len(set(map(bytes,m)))==128;return m

def task(i):
 k=p.fixture('structured-key',i);m=messages(i);s=p.schedule(k);x=p.bitslice(m);base=[p.evaluate(k,s,x,a) for a in range(6)];mat=np.empty((6,3,512,256),np.uint16);hd=np.empty((6,3,512,128),np.uint16)
 for bit in range(512):
  xx=x.copy();xx[:,bit]^=np.uint64(0xffffffffffffffff)
  for a in range(6):
   d=p.evaluate(k,s,xx,a)^base[a];mat[a,:,bit]=p.counts(d);hd[a,:,bit]=np.unpackbits(p.unslice(d),axis=-1).sum(-1)
 assert np.array_equal(mat.sum(-1),hd.sum(-1));np.savez_compressed(p.OUT/f'structured_{i:02}.npz',counts=mat,hamming=hd);(p.OUT/f'structured_{i:02}.json').write_text(json.dumps(dict(key=k.hex(),messages_sha256=H.sha256(m).hexdigest()),indent=2));print(i,'done',flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4) as e:list(e.map(task,range(16)))
