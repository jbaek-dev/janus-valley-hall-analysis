#!/usr/bin/env python3
# Parse <S_z> (bands.x lsigma) + layer projection (projwfc) at K and K'.
# Layer: atoms 1-3 (Mo,S,Se)=Mo-layer -> states 1-42 ; atoms 4-6 (W,Se,S)=W-layer -> states 43-84.
# VBM=band52, SO-partner=51, CBM=53. K=k-index21 (1-based), K'=61.
import re

def is_float(s):
    try: float(s); return True
    except: return False

def read_sigma(fn):
    L=open(fn).read().split('\n')
    m=re.search(r'nbnd=\s*(\d+),\s*nks=\s*(\d+)',L[0]); nbnd=int(m.group(1))
    i=1; ks=[]; vals=[]
    while i<len(L):
        p=L[i].split()
        if len(p)==3 and is_float(p[0]):
            ks.append(tuple(map(float,p))); i+=1; b=[]
            while len(b)<nbnd: b+=list(map(float,L[i].split())); i+=1
            vals.append(b)
        else: i+=1
    return ks,vals

sz_k,sz=read_sigma('bands_sz.dat.3')
sx_k,sx=read_sigma('bands_sz.dat.1')
sy_k,sy=read_sigma('bands_sz.dat.2')

# state -> layer
st_atom={}
for line in open('projwfc_sz.out'):
    m=re.match(r'\s*state #\s*(\d+):\s*atom\s*(\d+)',line)
    if m: st_atom[int(m.group(1))]=int(m.group(2))
def lyr(s): return 'Mo' if st_atom[s]<=3 else 'W'

# parse projwfc k-blocks in order; for each, dict band-> {state:weight}
text=open('projwfc_sz.out').read().split('\n')
kblocks=[]; cur=None; bnd=None
for line in text:
    mk=re.match(r'\s*k =\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)',line)
    if mk:
        cur={'k':(float(mk.group(1)),float(mk.group(2)),float(mk.group(3))),'bands':{}}
        kblocks.append(cur); bnd=None; continue
    if cur is None: continue
    me=re.match(r'\s*====\s*e\(\s*(\d+)\)',line)
    if me: bnd=int(me.group(1)); cur['bands'][bnd]={}; continue
    if bnd is not None:
        for c,s in re.findall(r'([01]\.\d+)\*\[#\s*(\d+)\]',line):
            cur['bands'][bnd][int(s)]=cur['bands'][bnd].get(int(s),0.0)+float(c)

def layer_weights(kb,band):
    d=kb['bands'].get(band,{}); mo=sum(w for s,w in d.items() if lyr(s)=='Mo'); w=sum(wt for s,wt in d.items() if lyr(s)=='W')
    tot=mo+w
    return mo,w,tot

def report(kidx,label):
    print(f"\n===== {label}  (k-index {kidx}, cart {sz_k[kidx-1]}) =====")
    print(f"{'band':>5} {'E_rel?':>6}  {'<Sx>':>7} {'<Sy>':>7} {'<Sz>':>7}   {'Mo-lyr':>7} {'W-lyr':>7} {'(|psi|^2)':>9}")
    kb=kblocks[kidx-1]
    for b in (50,51,52,53,54):
        zx=sx[kidx-1][b-1]; zy=sy[kidx-1][b-1]; zz=sz[kidx-1][b-1]
        mo,w,tot=layer_weights(kb,b)
        tag=' <-VBM' if b==52 else (' <-SOpart' if b==51 else (' <-CBM' if b==53 else ''))
        print(f"{b:>5} {'':>6}  {zx:>7.3f} {zy:>7.3f} {zz:>7.3f}   {mo:>7.3f} {w:>7.3f} {tot:>9.3f}{tag}")

# verify K index by coordinate (~0.3333,0.5804) and K' (~ -...)
for i,k in enumerate(sz_k,1):
    if abs(k[0]-0.3333)<0.01 and abs(k[1]-0.5804)<0.01: print("K found at k-index",i,k)
    if abs(k[0]+0.3333)<0.01 and abs(k[1]+0.5804)<0.01: print("K' found at k-index",i,k)

report(21,"K  (VBM valley)")
report(61,"K' (other valley)")
