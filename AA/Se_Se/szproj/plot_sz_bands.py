#!/usr/bin/env python3
# Spin/layer-resolved band structure (M-K-Gamma-K'-M') for AA MoSSe-WSSe Janus heterobilayer.
# (a) bands colored by <S_z>  -> spin-valley locking + Ising at K (in-plane ~0 at K-VBM)
# (b) bands colored by layer  -> type-II: VBM=W-layer (hole), CBM=Mo-layer (electron)
import re, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def isf(s):
    try: float(s); return True
    except: return False

def read_plot(fn):
    L=open(fn).read().split('\n')
    m=re.search(r'nbnd=\s*(\d+),\s*nks=\s*(\d+)',L[0]); nb=int(m.group(1))
    i=1; ks=[]; vals=[]
    while i<len(L):
        p=L[i].split()
        if len(p)==3 and isf(p[0]):
            ks.append([float(x) for x in p]); i+=1; b=[]
            while len(b)<nb: b+=[float(x) for x in L[i].split()]; i+=1
            vals.append(b)
        else: i+=1
    return np.array(ks), np.array(vals)

ks,E   = read_plot('bands_sz.dat')
_, SZ  = read_plot('bands_sz.dat.3')
nk,nb = E.shape
print('nk,nb =',nk,nb)

# --- layer (Mo-fraction) per (k,band) from projwfc ; atoms 1-3 (states 1-42)=Mo-layer ---
st_atom={}
for line in open('projwfc_sz.out'):
    mm=re.match(r'\s*state #\s*(\d+):\s*atom\s*(\d+)',line)
    if mm: st_atom[int(mm.group(1))]=int(mm.group(2))
def is_mo(s): return st_atom[s]<=3
MO=np.full((nk,nb),np.nan); ki=-1; bnd=None; mo=tot=0.0
for line in open('projwfc_sz.out'):
    if re.match(r'\s*k =\s+-?\d',line): ki+=1; bnd=None; continue
    if ki<0: continue
    me=re.match(r'\s*====\s*e\(\s*(\d+)\)',line)
    if me: bnd=int(me.group(1)); mo=0.0; tot=0.0; continue
    if bnd is not None:
        for c,s in re.findall(r'([01]\.\d+)\*\[#\s*(\d+)\]',line):
            c=float(c); s=int(s); tot+=c; mo+= c if is_mo(s) else 0.0
        if tot>0 and 0<=ki<nk and bnd-1<nb: MO[ki,bnd-1]=mo/tot
print('projwfc k-blocks parsed:',ki+1)

# k-distance along path
kd=np.zeros(nk)
for i in range(1,nk): kd[i]=kd[i-1]+np.linalg.norm(ks[i]-ks[i-1])
hs=[0,20,40,60,80]; hsl=['M','K','$\\Gamma$',"K'","M'"]
VBM=-5.5857; CBM=-4.2606
emin,emax=VBM-1.6, CBM+1.0

fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
order=np.argsort(np.abs(SZ).ravel())  # plot strong-spin last (on top)
for ax,C,cmap,vlim,lab,title in [
    (a1,SZ,'RdBu_r',(-0.5,0.5),r'$\langle S_z\rangle\ (\hbar)$','(a) spin  '+r'$\langle S_z\rangle$'),
    (a2,MO,'coolwarm',(0,1),'Mo-layer fraction  (1=Mo, 0=W)','(b) layer character')]:
    X=np.repeat(kd[:,None],nb,axis=1).ravel(); Y=E.ravel(); c=C.ravel()
    o=np.argsort(np.where(np.isnan(c),-9,np.abs(c-(0.5 if cmap=='coolwarm' else 0))))
    sc=ax.scatter(X[o],Y[o],c=c[o],cmap=cmap,vmin=vlim[0],vmax=vlim[1],s=7,linewidths=0)
    cb=fig.colorbar(sc,ax=ax,fraction=0.046,pad=0.02); cb.set_label(lab,fontsize=9)
    ax.set_ylim(emin,emax); ax.set_xlim(kd[0],kd[-1]); ax.set_title(title,fontsize=11)
    for i in hs: ax.axvline(kd[i],color='k',lw=0.4,alpha=0.35)
    ax.set_xticks([kd[i] for i in hs]); ax.set_xticklabels(hsl)
    ax.axhline(VBM,color='0.5',ls='--',lw=0.6); ax.axhline(CBM,color='0.5',ls='--',lw=0.6)
a1.set_ylabel('Energy (eV)')
# annotations placed in the (empty) gap window so scatter points never hide them
gap_mid=(VBM+CBM)/2
a1.annotate('K-VBM (hole)\n'+r'$\langle S_z\rangle$=+0.50, W-layer',xy=(kd[20],VBM),
            xytext=(kd[23],gap_mid),fontsize=8.5,ha='left',va='center',
            bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='0.6',lw=0.6,alpha=0.92),
            arrowprops=dict(arrowstyle='->',lw=0.8))
a2.annotate('CBM=Mo, VBM=W\n(type-II)',xy=(kd[20],CBM),xytext=(kd[23],gap_mid),
            fontsize=8.5,ha='left',va='center',
            bbox=dict(boxstyle='round,pad=0.25',fc='white',ec='0.6',lw=0.6,alpha=0.92),
            arrowprops=dict(arrowstyle='->',lw=0.8))
fig.suptitle('AA MoSSe–WSSe Janus heterobilayer: K-VBM Ising-locked (Rashba subdominant) + type-II',
             fontsize=10)
fig.tight_layout(rect=[0,0,1,0.96])
out='sz_layer_bands.png'; fig.savefig(out,dpi=180)
print('saved',out)
# quick numeric recap
ik=20  # K
print('K-VBM(b52): Sz=%.3f  Mo-frac=%.3f'%(SZ[ik,51],MO[ik,51]))
print('K-CBM(b53): Sz=%.3f  Mo-frac=%.3f'%(SZ[ik,52],MO[ik,52]))
