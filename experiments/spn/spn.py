import numpy as np, hashlib, pathlib, json, time, sys, csv
from candidate_a import Schedule,reference,forced_neuron
ROOT=pathlib.Path(__file__).resolve().parent; DATA=ROOT.parents[1]/'generated'
R=[8];MODES=['full','no_feedback']; EYE=np.eye(512,dtype=np.uint8); ids=np.arange(32);powers=1<<np.arange(7);bits=((np.arange(128)[:,None]>>np.arange(7))&1)
def fixture(label,i,n=64):return hashlib.shake_256(b'CAIANIELLO-NET/Q03/v1/'+label.encode()+b'\0'+i.to_bytes(8,'big')).digest(n)
def setup(key):
 s=Schedule.build(key);tab=np.array([[forced_neuron(n,tuple(map(int,t[:4])),int(t[4]),int(t[5]),int(t[6]),'full') for t in bits] for n in s.neurons],np.uint8);return s,tab

def batch(m,sc,tab,mode,last=8):
 x=np.unpackbits(m,axis=1)^np.unpackbits(np.frombuffer(sc.key,np.uint8));h=np.zeros((len(x),32,4),np.uint8);sb=np.array(sc.sbox,np.uint8)
 for r in range(last):
  z=np.unpackbits(sb[(np.packbits(x,axis=1).astype(np.uint16)+37*r)&255],axis=1)[:,sc.pboxes[r]]
  if mode=='full':
   q=(h[:,:,0]+2*h[:,:,1]+4*h[:,:,2]+8*h[:,:,3]+16*np.roll(h[:,:,0],1,axis=1)+32*np.roll(h[:,:,0],-1,axis=1)+64*z[:,:32]);y=tab[ids,q];h=np.concatenate((y[:,:,None],h[:,:,:3]),2);z[:,256:]^=np.tile(y,(1,8))
  x=z
 v=x[:,:256]^x[:,256:];return np.packbits(v^np.roll(v,168,1)^np.roll(v,248,1),axis=1)
def one(k):
 key=fixture('sac-key',k);m=np.frombuffer(fixture('sac-messages',k,128*64),np.uint8).reshape(128,64);sc,tab=setup(key);cts=np.zeros((2,512,256),np.uint16);hd=np.empty((2,512,128),np.uint16);t=time.monotonic();checks=0
 for i,mode in enumerate(MODES):
  base=batch(m,sc,tab,mode)
  for j in (0,1,2,3,31,63,95,127):
   assert base[j].tobytes()==reference(m[j].tobytes(),sc,mode,(8,))[8];checks+=1
  for lo in range(0,512,32):
   mm=np.tile(m,(32,1));mm=mm.reshape(32,128,64);idx=np.arange(lo,lo+32);mm[np.arange(32),:,idx//8]^=(1<<(7-idx%8)).astype(np.uint8)[:,None];v=batch(mm.reshape(-1,64),sc,tab,mode).reshape(32,128,32)^base[None,:,:];d=np.unpackbits(v,axis=-1);cts[i,lo:lo+32]=d.sum(1);hd[i,lo:lo+32]=d.sum(2)
  assert np.array_equal(cts[i].sum(1),hd[i].sum(1))
  for b,j in [(0,0),(255,1),(511,127)]:
   a=bytearray(m[j]);a[b//8]^=1<<(7-b%8);z=reference(bytes(a),sc,mode,(8,))[8];assert sum((u^v).bit_count() for u,v in zip(z,base[j]))==hd[i,b,j];checks+=1
 np.savez_compressed(ROOT/f'spn_{k:02}.npz',counts=cts,hamming=hd);print(k,'checks',checks,'seconds',round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
 for k in map(int,sys.argv[1:]):one(k)
