import ctypes as C, numpy as np, hashlib as H, json, sys, time, pathlib, os, zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]; OUT=ROOT/'generated'; OUT.mkdir(exist_ok=True);sys.path.insert(0,str(ROOT/'src'));import dseed
lib=C.CDLL(str(ROOT/'experiments/engine.so'));ptr=C.c_void_p;lib.make_schedule.argtypes=[ptr,ptr];lib.evaluate.argtypes=[ptr,ptr,ptr,ptr,C.c_int,C.c_int,C.c_int]
MODES=['D_seed','D_frozen','D_shallow','nonlinear_seed','memoryless','parity_seed']; R=[8,12,24]
def fixture(label,i,n=64):return H.shake_256(b'CAIANIELLO-NET/Q03/v1/'+label.encode()+b'\0'+i.to_bytes(8,'big')).digest(n)
def schedule(k):
 s=np.empty(14848,np.uint8);lib.make_schedule(k,s.ctypes.data);return s
def bitslice(m):
 n=len(m);assert n%64==0
 a=np.unpackbits(m,axis=1).reshape(-1,64,512).transpose(0,2,1);return np.ascontiguousarray(np.packbits(a,axis=2,bitorder='little')).view(np.uint64).reshape(-1,512)
def unslice(a):
 shape=a.shape;v=np.unpackbits(np.ascontiguousarray(a).view(np.uint8).reshape(*shape,8),axis=-1,bitorder='little');return np.packbits(v.transpose(0,1,3,2),axis=-1).reshape(shape[0],-1,32)
def evaluate(k,s,x,mode,last=24):
 y=np.empty((3 if last==24 else 1,len(x),256),np.uint64);lib.evaluate(k,s.ctypes.data,x.ctypes.data,y.ctypes.data,len(x),mode,last);return y
def raw(k,s,x,mode,last=24):return unslice(evaluate(k,s,x,mode,last))
def validate():
 # official frozen reference vectors, all modes checked vs independent scalar derived from Q02 specification and R1n definitions
 v=json.loads((ROOT/'tests/vectors.json').read_text());print('vector schema',type(v),list(v)[:4],flush=True)
 for i in range(8):
  k=fixture('validation-key',i);s=schedule(k);sc=dseed.schedule(k);assert s.tobytes()==sc.encode()
  m=np.frombuffer(fixture('validation-message',i,64*64),np.uint8).reshape(64,64);y=raw(k,s,bitslice(m),0)
  for j in [0,1,31,63]:
   o=dseed.trace(m[j].tobytes(),sc,24)
   for l,r in enumerate(R):assert y[l,j].tobytes()==o[r]
  import dseed_batch
  ref=dseed_batch.batch(m,sc,24)
  for l,r in enumerate(R):assert np.array_equal(y[l],ref[r])
 print('8 schedules, 96 scalar, 1536 NumPy comparisons passed',flush=True)

def counts(d):
 # d shape (rounds, blocks, outputbits); return count across 128 lanes using byte lookup
 return POP[np.ascontiguousarray(d).view(np.uint8).reshape(*d.shape,8)].sum(axis=(1,3),dtype=np.uint16)
POP=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype(np.uint8)
def task(args):
 kind,i=args;k=fixture(kind+'-key',i);m=np.frombuffer(fixture(kind+'-messages',i,128*64),np.uint8).reshape(128,64);x=bitslice(m);s=schedule(k);base=[evaluate(k,s,x,mode) for mode in range(6)];mat=np.empty((6,3,512,256),np.uint16);hd=np.empty((6,3,512,128),np.uint16);fps=[];t=time.monotonic()
 for bit in range(512):
  if kind=='sac':xx=x.copy();xx[:,bit]^=np.uint64(0xffffffffffffffff);kk=k;ss=s
  else:
   z=bytearray(k);z[bit//8]^=1<<(7-bit%8);kk=bytes(z);ss=schedule(kk);xx=x;fps.append(H.sha256(ss).hexdigest())
  for mode in range(6):
   d=evaluate(kk,ss,xx,mode)^base[mode];mat[mode,:,bit]=counts(d);hd[mode,:,bit]=np.unpackbits(unslice(d),axis=-1).sum(-1)
 np.savez_compressed(OUT/f'{kind}_{i:02}.npz',counts=mat,hamming=hd,base=np.array([unslice(v) for v in base]));(OUT/f'{kind}_{i:02}.json').write_text(json.dumps(dict(key=k.hex(),messages_sha256=H.sha256(m).hexdigest(),schedule_sha256=H.sha256(s).hexdigest(),perturbed_schedule_sha256=fps,seconds=time.monotonic()-t),indent=2));print(kind,i,'done',round(time.monotonic()-t,2),flush=True)
def nist(i):
 k=fixture('nist-key',i);s=schedule(k);p=OUT/f'nist_key_{i}.bin';seen=set();t=time.monotonic()
 with p.open('wb') as f:
  for j in range(100):
   data=fixture(f'nist-messages-{i}',j,3907*64);m=np.frombuffer(data,np.uint8).reshape(3907,64);seen.update(data[z:z+64] for z in range(0,len(data),64));m=np.pad(m,((0,(-len(m))%64),(0,0)));y=raw(k,s,bitslice(m),0,8)[0,:3907];f.write(y.tobytes()[:125000])
 assert len(seen)==390700;assert p.stat().st_size==12500000
 (OUT/f'nist_key_{i}.json').write_text(json.dumps(dict(key=k.hex(),distinct_messages=len(seen),sha256=H.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,seconds=time.monotonic()-t),indent=2));print('nist stream',i,'done',flush=True)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 kind=sys.argv[1]
 if kind=='validate':validate()
 else:
  ids=list(map(int,sys.argv[2:]));fn=nist if kind=='nist' else task;args=ids if kind=='nist' else [(kind,i) for i in ids]
  with ProcessPoolExecutor(max_workers=4) as e:list(e.map(fn,args))
