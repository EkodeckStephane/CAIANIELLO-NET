import numpy as np, ctypes as ct, math, json,csv,sys,hashlib
from scipy.special import gammaincc, ndtr, erfc
from pathlib import Path
from scipy.fft import rfft
P=Path(__file__).resolve().parent
lib=ct.CDLL(str(P/'core.so')); ptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'); lib.stats.argtypes=[np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS'),ct.c_int]+[ptr]*9+[ct.POINTER(ct.c_double)]
# All unbordered binary templates of length 9; an unbordered template cannot overlap itself.
templates=[t for t in range(512) if all((t>>(9-j)) != (t&((1<<j)-1)) for j in range(1,9))];assert len(templates)==148

def chi(count,probs):
 a=np.asarray(count,dtype=float);e=a.sum()*np.asarray(probs);return float(gammaincc((len(a)-1)/2, np.sum((a-e)**2/e)/2))
def cusum(z,n):
 if not z:return 1.
 root=np.sqrt(n);a=np.arange(math.floor((-n/z+1)/4),math.floor((n/z-1)/4)+1);b=np.arange(math.floor((-n/z-3)/4),math.floor((n/z-1)/4)+1)
 return float(1-np.sum(ndtr((4*a+1)*z/root)-ndtr((4*a-1)*z/root))+np.sum(ndtr((4*b+3)*z/root)-ndtr((4*b+1)*z/root)))
def overlap_probs():
 eta=(1032-9+1)/512/2
 p=[math.exp(-eta)]+[sum(math.exp(-eta)*2**(-u)*eta**l/math.factorial(l)*math.comb(u-1,l-1) for l in range(1,u+1)) for u in range(1,5)];return p+[1-sum(p)]
def exact_overlap():
 a=np.zeros((9,6));a[0,0]=1.
 for _ in range(1032):
  z=np.zeros_like(a);z[0]=a.sum(0)/2;z[1:]=a[:-1]/2;z[8,1:]+=a[8,:-1]/2;z[8,5]+=a[8,5]/2;a=z
 return a.sum(0)
EXACT_OVERLAP=exact_overlap()
def evaluate(b, appendix2010=False):
 n=len(b);assert n==1000000
 a=[np.zeros(s,dtype=np.int32) for s in [3,7,7,4096,6,65536,54,19,1]];u=ct.c_double();lib.stats(b,n,*a,ct.byref(u));rank,long,lc,non,ov,seq,exc,vis,J=a;J=int(J[0]);out={}
 s=2*int(b.sum())-n;f=b.mean();out['Frequency']=float(erfc(abs(s)/np.sqrt(2*n)))
 counts=b[:n//128*128].reshape(-1,128).sum(1);out['BlockFrequency']=float(gammaincc(len(counts)/2,2*np.sum((counts-64)**2/128)))
 walk=np.cumsum(b.astype(np.int32)*2-1);out['CumulativeSums/forward']=cusum(int(np.max(np.abs(walk))),n);out['CumulativeSums/reverse']=cusum(int(np.max(np.abs(s-np.r_[0,walk[:-1]]))),n)
 v=1+np.count_nonzero(b[1:]!=b[:-1]);out['Runs']=0. if abs(f-.5)>=2/np.sqrt(n) else float(erfc(abs(v-2*n*f*(1-f))/(2*np.sqrt(2*n)*f*(1-f))))
 out['LongestRun']=chi(long,[.0882,.2092,.2483,.1933,.1208,.0675,.0727]);pr=lambda r: 2.**(r*(64-r)-1024)*math.prod((1-2.**(i-32))**2/(1-2.**(i-r)) for i in range(r)); p32,p31=pr(32),pr(31);out['Rank']=chi(rank,[p32,p31,1-p32-p31])
 # 2010 spectral correction: first n/2 Fourier magnitudes, excluding Nyquist.
 mag=np.abs(rfft(b.astype(np.float64)*2-1)[:n//2]);d=(np.count_nonzero(mag<np.sqrt(np.log(20)*n))-.95*n/2)/np.sqrt(n*.95*.05/4);out['SpectralDFT']=float(erfc(abs(d)/np.sqrt(2)))
 M=n//8;lam=(M-8)/512;var=M*(1/512-17/512**2)
 for t in templates:out[f'NonOverlappingTemplate/{t:09b}']=float(gammaincc(4,np.sum((non.reshape(8,512)[:,t]-lam)**2/var)/2))
 out['OverlappingTemplate']=chi(ov,overlap_probs() if appendix2010 else EXACT_OVERLAP)
 K=n//7-1280;c=.7-.8/7+(4+32/7)*K**(-3/7)/15;out['Universal']=float(erfc(abs(u.value-6.1962507)/(np.sqrt(2)*c*np.sqrt(3.125/K))))
 def psi(m):
  q=seq.reshape(2**m,-1).sum(1).astype(float);return 2**m/n*np.sum(q*q)-n
 out['Serial/delta1']=float(gammaincc(2**14,(psi(16)-psi(15))/2));out['Serial/delta2']=float(gammaincc(2**13,(psi(16)-2*psi(15)+psi(14))/2))
 def phi(m):
  p=seq.reshape(2**m,-1).sum(1)/n;p=p[p>0];return np.sum(p*np.log(p))
 out['ApproximateEntropy']=float(gammaincc(512,n*(np.log(2)-phi(10)+phi(11))))
 out['LinearComplexity']=chi(lc,[.01047,.03125,.125,.5,.25,.0625,.020833])
 for x in [*range(-4,0),*range(1,5)]:
  p=1/(2*abs(x));probs=[1-p]+[p*p*(1-p)**(k-1) for k in range(1,5)]+[p*(1-p)**4];out[f'RandomExcursions/{x:+d}']=chi(exc.reshape(9,6)[x+4],probs) if J>=500 else None
 for x in [*range(-9,0),*range(1,10)]:out[f'RandomExcursionsVariant/{x:+d}']=float(erfc(abs(int(vis[x+9])-J)/np.sqrt(2*J*(4*abs(x)-2)))) if J>=500 else None
 assert len(out)==188,(len(out),list(out));assert all(v is None or 0<=v<=1 for v in out.values());return out,J
# MPFR reconstructs binary digits including leading integer bits, as NIST Appendix F.3 RealDigits does.
class MPFR(ct.Structure):_fields_=[('prec',ct.c_long),('sign',ct.c_int),('exp',ct.c_long),('limbs',ct.c_void_p)]
def digits(name,extra):
 m=ct.CDLL('libmpfr.so.6');p=ct.pointer(MPFR());m.mpfr_init2.argtypes=[ct.POINTER(MPFR),ct.c_long];m.mpfr_init2(p,1000000+extra);m.mpfr_set_ui.argtypes=[ct.POINTER(MPFR),ct.c_ulong,ct.c_int];m.mpfr_const_pi.argtypes=[ct.POINTER(MPFR),ct.c_int];m.mpfr_exp.argtypes=[ct.POINTER(MPFR),ct.POINTER(MPFR),ct.c_int];m.mpfr_sqrt.argtypes=m.mpfr_exp.argtypes
 if name=='pi':m.mpfr_const_pi(p,0)
 elif name=='e':m.mpfr_set_ui(p,1,0);m.mpfr_exp(p,p,0)
 else:m.mpfr_set_ui(p,int(name[-1]),0);m.mpfr_sqrt(p,p,0)
 exp=ct.c_long();m.mpfr_get_str.argtypes=[ct.c_void_p,ct.POINTER(ct.c_long),ct.c_int,ct.c_size_t,ct.POINTER(MPFR),ct.c_int];m.mpfr_get_str.restype=ct.c_void_p;m.mpfr_free_str.argtypes=[ct.c_void_p];m.mpfr_clear.argtypes=[ct.POINTER(MPFR)];s=m.mpfr_get_str(None,ct.byref(exp),2,1000000,p,1);raw=ct.string_at(s);m.mpfr_free_str(s);m.mpfr_clear(p);return np.frombuffer(raw,dtype=np.uint8)-48
keys=['Frequency','BlockFrequency','CumulativeSums/forward','CumulativeSums/reverse','Runs','LongestRun','Rank','SpectralDFT','NonOverlappingTemplate/000000001','OverlappingTemplate','Universal','ApproximateEntropy','RandomExcursions/+1','RandomExcursionsVariant/-1','LinearComplexity','Serial/delta1']
ref={'pi':[.578211,.380615,.628308,.663369,.419268,.024390,.083553,.010186,.165757,.296897,.669012,.361595,.844143,.760966,.255475,.143005], 'e':[.953749,.211072,.669887,.724266,.561917,.718945,.306156,.847187,.078790,.110434,.282568,.700073,.786868,.826009,.826335,.766182], 'sqrt2':[.811881,.833222,.879009,.957206,.313427,.012117,.823810,.581909,.569461,.791982,.130805,.884740,.216235,.566118,.317127,.861925]}
def validate():
 rows=[]
 for name,expected in ref.items():
  b=digits(name,100);assert np.array_equal(b,digits(name,200));out,J=evaluate(b,appendix2010=True)
  for k,p in zip(keys,expected):rows.append({'fixture':name,'test':k,'expected_2010':p,'observed':out[k],'abs_error':abs(out[k]-p) if out[k] is not None else None})
  print(name,'J=',J,[(r['test'],round(r['abs_error'],6) if r['abs_error'] is not None else None) for r in rows if r['fixture']==name],flush=True)
 with open(P/'validation.json','w') as f:json.dump(rows,f,indent=2)
 return rows
if __name__=='__main__':
 if len(sys.argv)==1:validate();sys.exit(0)
 k=int(sys.argv[1]);src=(Path(sys.argv[2]) if len(sys.argv)>2 else P/'streams')/f'nist_key_{k}.bin';raw=np.fromfile(src,dtype=np.uint8);assert raw.size==12500000
 rows=[]
 for i,b in enumerate(raw.reshape(100,125000)):
  o,j=evaluate(np.unpackbits(b));rows.append({'sequence':i,'cycles':j,'p':o});
  if (i+1)%10==0:print(k,i+1,flush=True)
 with open(P/f'key_{k}_pvalues.json','w') as f:json.dump(rows,f,indent=1)
