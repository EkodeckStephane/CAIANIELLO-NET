from pathlib import Path
import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'generated';fig=out/'figures';fig.mkdir(exist_ok=True)
labels=['D-Seed','Frozen history','Shallow history','Nonlinear recurrent','Memoryless','Parity recurrent']
for kind in ['sac','key']:
 c=np.load(out/f'{kind}_pooled.npz')['counts']/2048
 for j,r in enumerate([8,12,24]):
  f,axes=plt.subplots(2,3,figsize=(12,10),constrained_layout=True)
  for a,ax in enumerate(axes.ravel()):
   im=ax.imshow(c[a,j],vmin=.4,vmax=.6,cmap='RdBu_r',aspect='auto',interpolation='nearest');ax.set_title(labels[a]);ax.set_xlabel('Output bit');ax.set_ylabel('Perturbed bit');
  f.colorbar(im,ax=axes.ravel().tolist(),label='Empirical flip probability (clipped at 0.4/0.6)');f.suptitle(f'{kind.upper()} | R={r} | pooled across 16 keys');f.savefig(fig/f'{kind}_R{r}_pooled.png',dpi=150);plt.close(f)
 # conditional SAC/key per-key D-Seed R8 (scale deliberately not same as pooled)
 f,axes=plt.subplots(4,4,figsize=(14,14),constrained_layout=True)
 for i,ax in enumerate(axes.ravel()):
  c=np.load(out/f'{kind}_{i:02}.npz')['counts'][0,0]/128;im=ax.imshow(c,vmin=.25,vmax=.75,cmap='RdBu_r',aspect='auto',interpolation='nearest');ax.set_title(f'Key {i}');ax.set_xlabel('Output bit');ax.set_ylabel('Perturbed bit')
 f.colorbar(im,ax=axes.ravel().tolist(),label='Empirical flip probability');f.suptitle(f'{kind.upper()} | D-Seed | R=8 | per-key');f.savefig(fig/f'{kind}_R8_D_seed_per_key.png',dpi=150);plt.close(f)
s=json.loads((out/'summary.json').read_text());f,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
for a,mode in enumerate(['D_seed','D_frozen','D_shallow','nonlinear_seed','memoryless']):
 row=next(x for x in s['sac']['rows'] if x['mode']==mode and x['round']==8);h=np.array(row['hd_hist']);x=np.flatnonzero(h);ax.plot(x,h[x],'.-',label=labels[a],markersize=2,linewidth=.8)
ax.set_yscale('log');ax.set_xlabel('Hamming distance (bits)');ax.set_ylabel('Number of perturbations (log scale)');ax.set_title('Fixed-key SAC diagnostic, R8 | 1,048,576 flips per architecture');ax.legend();f.savefig(fig/'sac_R8_hamming_tail.png',dpi=180);plt.close(f)
