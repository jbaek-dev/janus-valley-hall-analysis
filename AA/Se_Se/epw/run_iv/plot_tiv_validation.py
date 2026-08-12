#!/usr/bin/env python3
# tau_iv(T): first-principles (this work, Janus heterobilayer) vs EXPERIMENTS on
# analogous type-II heterostructures (resident hole in W-layer). Validation figure.
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HBAR=0.6582119; kB=0.0861733   # meV*ps , meV/K
# this work (band 28, g90 patch): Im[Sigma](T) in meV -> tau_iv(T) ns
T  = np.array([25,50,100,150,200,250,300,350,400.])
Im = np.array([6.9999e-7,5.8751e-6,3.7508e-5,8.2144e-5,1.3052e-4,1.7977e-4,2.2891e-4,2.7763e-4,3.2586e-4])
tau= HBAR/(2*Im)/1e3
w=14.8; A=Im[6]/(1.0/(np.exp(w/(kB*300))-1))          # single zone-corner phonon, anchor @300K
Tg=np.linspace(42,410,400); tau_fit=HBAR/(2*A/(np.exp(w/(kB*Tg))-1))/1e3
tau_rt=(1.511+1.505)/2
i77=HBAR/(2*A/(np.exp(w/(kB*77))-1))/1e3

fig,ax=plt.subplots(figsize=(10.5,4.8))
m=T>=50
ax.semilogy(T[m],tau[m],'o',ms=7,color='C0',label='this work (EPW, Janus heterobilayer)')
ax.semilogy(T[~m],tau[~m],'o',ms=7,mfc='white',mec='C0',label='25 K (noise-floor)')
ax.semilogy(Tg,tau_fit,'-',color='C0',lw=1.5,label=r'single zone-corner phonon ($\hbar\omega$=15 meV)')
ax.semilogy([300],[tau_rt],'s',ms=11,color='C1',label='RT grid-converged ~1.5 ns (this work)')
# experiments: type-II, resident hole in W-layer (same class & mechanism)
ax.errorbar([77],[10],yerr=[[4],[12]],fmt='s',ms=10,color='C3',capsize=3,
            label=r'Kim/Wang 2017 expt, 77 K (WSe$_2$/MoS$_2$)')
ax.semilogy([10],[40000],'^',ms=12,color='C3',mfc='white',mec='C3',
            label=r'Kim/Wang 2017, 10 K (>40 $\mu$s)')
ax.annotate('',xy=(10,1.3e5),xytext=(10,4.3e4),arrowprops=dict(arrowstyle='->',color='C3'))
ax.semilogy([10],[20000],'D',ms=9,color='C2',label=r'Jin 2018, 10 K (20 $\mu$s, WS$_2$/WSe$_2$)')
ax.semilogy([5],[2000],'*',ms=15,color='0.55',label=r'Dey 2017, 5 K (monolayer, scale)')
ax.set_xlabel('Temperature (K)'); ax.set_ylabel(r'intervalley valley lifetime  $\tau_{iv}$  (ns)')
ax.set_xlim(-4,414); ax.set_ylim(0.7,2.8e5)
ax.legend(fontsize=7.6,loc='upper right',framealpha=0.96)
ax.set_title('Hole valley lifetime: first-principles vs experiment\n(type-II heterostructures, resident hole in W-layer)',fontsize=10)
ax.annotate(r'77 K:  calc ~%.0f ns  $\approx$  expt ~10 ns'%i77,xy=(77,11),xytext=(112,42),
            fontsize=8.5,color='C3',arrowprops=dict(arrowstyle='->',color='C3'))
ax.text(285,2.05,'RT prediction',fontsize=8,color='C1',ha='center')
fig.tight_layout(); fig.savefig('tiv_validation.png',dpi=180)
print('saved tiv_validation.png   tau_iv(77K)_fit = %.1f ns  (expt ~10 ns)'%i77)
