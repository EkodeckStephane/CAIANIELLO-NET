import sys, pathlib, subprocess, shutil, concurrent.futures, hashlib,json
P=pathlib.Path(__file__).resolve().parent; S=P/'sts-2.1.2/sts-2.1.2'; B=P.parent/'generated'; a=int(sys.argv[1]); count=int(sys.argv[2]); assert 0<=a<a+count<=100

def run(k):
 w=P/f'K{k}_{a:03d}'; w.mkdir(exist_ok=True); d=w/'experiments'; shutil.copytree(S/'experiments',d,dirs_exist_ok=True); t=w/'templates';
 if not t.exists():t.symlink_to(S/'templates',target_is_directory=True)
 f=B/f'nist_key_{k}.bin'; data=f.read_bytes(); assert hashlib.sha256(data).hexdigest()==json.loads(f.with_suffix('.json').read_text())['sha256']; (w/'input.bin').write_bytes(data[a*125000:(a+count)*125000]);
 with (w/'run.log').open('w') as log: subprocess.run([str(S/'assess'),'1000000'],cwd=w,input=f'0\ninput.bin\n1\n0\n{count}\n1\n',text=True,stdout=log,stderr=subprocess.STDOUT,check=False)
 assert 'Statistical Testing Complete' in (w/'run.log').read_text(); assert len((d/'AlgorithmTesting'/'NonOverlappingTemplate'/'results.txt').read_text().splitlines())==148*count; (w/'input.bin').unlink(); print(k,a,count,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex: list(ex.map(run,range(4)))
