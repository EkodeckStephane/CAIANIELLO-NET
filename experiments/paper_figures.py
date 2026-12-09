"""Regenerate the manuscript's numerical figures and per-key table rows.
Usage: python experiments/paper_figures.py [data_dir] [output_dir]
Default data directory: generated/ (after Q03); default output: generated/paper/.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'generated'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'generated/paper'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.labelsize':9,
                     'savefig.bbox':'tight','pdf.fonttype':42})
labels = ['CAIANIELLO-NET','Frozen','Shallow','Nonlinear','Memoryless','Parity']
rounds = (8,12,24)

def save(fig,name):
    fig.savefig(OUT / (name+'.pdf'))
    plt.close(fig)

pooled = {}
hist = np.zeros((6,3,257),dtype=np.int64)
rows = []
for kind in ('sac','key'):
    counts = []
    for k in range(16):
        with np.load(DATA / f'{kind}_{k:02}.npz',allow_pickle=False) as d:
            c,h = d['counts'],d['hamming']
            assert c.shape == (6,3,512,256) and h.shape == (6,3,512,128)
            counts.append(c)
            for j,R in enumerate(rounds):
                m = c[0,j]/128.; w = h[0,j]
                rows.append([kind,k,R,m.mean(),np.abs(m-.5).mean(),int(w.min()),int(w.max()),int((w<=64).sum()),int((w==3).sum())])
                if kind == 'sac':
                    for i in range(6): hist[i,j] += np.bincount(h[i,j].ravel(),minlength=257)
    counts = np.stack(counts)
    pooled[kind] = counts.sum(0)/2048
    for a in (0,8):
        fig,axes = plt.subplots(4,2,figsize=(7,9),constrained_layout=True,sharex=True,sharey=True)
        for k,ax in enumerate(axes.flat,a):
            im = ax.imshow(counts[k,0,0]/128,origin='lower',aspect='auto',vmin=.32,vmax=.68,cmap='RdBu_r',interpolation='nearest')
            ax.set_title(f'Key {k:02d}'); ax.set_xticks([0,127,255]); ax.set_yticks([0,255,511])
            if k%2==0: ax.set_ylabel('Input bit')
            if k>=a+6: ax.set_xlabel('Output bit')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Observed change probability',shrink=.8)
        save(fig,f'{kind}_keys_{a:02d}')
    for j,R in enumerate(rounds):
        fig,axes = plt.subplots(2,3,figsize=(8,4.8),constrained_layout=True,sharex=True,sharey=True)
        for i,ax in enumerate(axes.flat):
            im = ax.imshow(pooled[kind][i,j],origin='lower',aspect='auto',vmin=.45,vmax=.55,cmap='RdBu_r',interpolation='nearest')
            ax.set_title(labels[i]); ax.set_xticks([0,255]); ax.set_yticks([0,511])
            if i%3==0: ax.set_ylabel('Input bit')
            if i>=3: ax.set_xlabel('Output bit')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Probability (clipped scale)',shrink=.8)
        save(fig,f'{kind}_pooled_R{R}')
with (OUT/'per_key.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['campaign','key','round','mean','mae','min','max','le64','weight3']); w.writerows(rows)
fig,ax = plt.subplots(1,2,figsize=(9,5),constrained_layout=True)
for a,kind,name in zip(ax,['sac','key'],['Message','Key']):
    im=a.imshow(pooled[kind][0,0],aspect='auto',vmin=.44,vmax=.56,interpolation='nearest',cmap='RdBu_r')
    a.set_title(name); a.set_xlabel('Output bit'); a.set_ylabel('Perturbed bit')
fig.colorbar(im,ax=ax,shrink=.85,label='Change probability'); save(fig,'matrices')
fig,ax=plt.subplots(figsize=(8,4.2),constrained_layout=True)
for i in (0,1,3):
    h=hist[i,0]; x=np.flatnonzero(h); ax.plot(x,h[x],'.-',label=labels[i],ms=2,lw=.8)
ax.set_yscale('log'); ax.set(xlabel='Hamming weight',ylabel='Count',xlim=(0,180)); ax.legend(); save(fig,'tail')
rt=json.loads((ROOT/'results/runtime_final.json').read_text())['medians']
fig,ax=plt.subplots(figsize=(6.7,3.5),constrained_layout=True)
for mode,name in [('D_seed',labels[0]),('full','SPN full'),('no_feedback','SPN no feedback')]:
    ax.plot([4,6,8,12,24],[rt[f'{mode}_{r}'] for r in (4,6,8,12,24)],'o-',label=name)
ax.set(xlabel='Round count',ylabel='Median time per 512 messages (ms)'); ax.grid(alpha=.2); ax.legend(); save(fig,'runtime_rounds')
mer=json.loads((ROOT/'results/merge_summary.json').read_text())
fig,axes=plt.subplots(2,1,figsize=(7,5),constrained_layout=True,sharex=True)
for ax,kind,title in zip(axes,['sac','structured'],['Uniform messages','Structured messages']):
    d=mer[kind]['by_key']; x=np.arange(16)
    ax.bar(x-.19,[v['cancel'] for v in d],.38,label='Equal half-state at R1')
    ax.bar(x+.19,[v['merge'] for v in d],.38,label='Complete coalescence')
    ax.set_ylabel('Perturbations'); ax.set_title(title); ax.legend(loc='upper right',fontsize=8); ax.set_xticks(x)
axes[-1].set_xlabel('Key index within cohort'); save(fig,'merge_by_key')
print(f'{len(rows)} per-key rows and 14 numerical figures written to {OUT}')
