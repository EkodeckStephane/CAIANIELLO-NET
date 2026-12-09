from spn import *
import ctypes as C
lib=C.CDLL(str(ROOT/'spn_native.so'));ptr=C.c_void_p;lib.spn_schedule.argtypes=[ptr,ptr];lib.spn_eval.argtypes=[ptr,ptr,ptr,ptr,C.c_int,C.c_int,C.c_int];lib.spn_size.restype=C.c_int
SIZ=lib.spn_size()
def schedule(k):
 s=np.empty(SIZ,np.uint8);lib.spn_schedule(k,s.ctypes.data);return s
def eval(k,s,m,mode,r=8):
 m=np.ascontiguousarray(m);o=np.empty((len(m),32),np.uint8);lib.spn_eval(k,s.ctypes.data,m.ctypes.data,o.ctypes.data,len(m),int(mode=='full'),r);return o

def compare(k,m,s):
 sc,tab=setup(k);assert s[:256].tobytes()==bytes(sc.sbox);assert np.array_equal(s[256:4352].reshape(32,128),tab);assert np.array_equal(s[4352:].view(np.uint16).reshape(24,512),sc.pboxes)
 for mode in MODES:assert np.array_equal(eval(k,s,m,mode),batch(m,sc,tab,mode))
 return 2*len(m)
def one(k):
 key=fixture('key-key',k);m=np.frombuffer(fixture('key-messages',k,128*64),np.uint8).reshape(128,64);s=schedule(key);base=[eval(key,s,m,mode) for mode in MODES];cts=np.empty((2,512,256),np.uint16);hd=np.empty((2,512,128),np.uint16);checks=compare(key,m,s);t=time.monotonic()
 for bit in range(512):
  kk=bytearray(key);kk[bit//8]^=1<<(7-bit%8);kk=bytes(kk);ss=schedule(kk)
  if bit in (0,255,511):checks+=compare(kk,m[:8],ss)
  for i,mode in enumerate(MODES):
   diff=np.unpackbits(eval(kk,ss,m,mode)^base[i],axis=1);cts[i,bit]=diff.sum(0);hd[i,bit]=diff.sum(1)
 assert np.array_equal(cts.sum(-1),hd.sum(-1));np.savez_compressed(ROOT/f'key_spn_{k:02}.npz',counts=cts,hamming=hd);print(k,checks,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
 for k in map(int,sys.argv[1:]):one(k)
