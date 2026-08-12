#!/usr/bin/env python3
# Conceptual: valley signal lifetime = the FASTER of two clocks vs T.
#   tau_valley (intervalley flip)  = THIS WORK (computed) + Kim/Wang (measured)  [solid, real]
#   tau_rec    (recombination)     = SCHEMATIC ~us (resident-hole population; type-II long) [dashed]
# Crossover: cryo -> recombination-limited ; RT -> valley-flip-limited.
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# tau_valley points: 10K & 77K = Kim/Wang valley expt ; 25-400K = this work (EPW)
Tp = np.array([10,25,50,77,100,150,200,250,300,350,400.])
tvp= np.array([40000,470,56,10,8.8,4.0,2.5,1.83,1.44,1.19,1.01])   # ns
Tg = np.linspace(10,405,600)
tval=10**np.interp(Tg,Tp,np.log10(tvp))
trec=1000.0*np.ones_like(Tg)                       # SCHEMATIC ~1 us (Kim/Wang 10K population)
teff=np.minimum(tval,trec)                         # observable = faster clock
Tx=Tg[np.argmin(np.abs(tval-trec))]

fig,ax=plt.subplots(figsize=(7.4,5.5))
ax.axvspan(0,Tx,color='C0',alpha=0.08); ax.axvspan(Tx,410,color='C1',alpha=0.08)
ax.text(0.025,0.975,r'valley-flip-limited  (= our $\tau_{iv}$)',transform=ax.transAxes,
        color='C1',fontsize=9.5,ha='left',va='top',fontweight='bold')
ax.text(0.025,0.915,'recombination-limited (cryo)',transform=ax.transAxes,
        color='C0',fontsize=9.5,ha='left',va='top',fontweight='bold')
# observable envelope (thick faint)
ax.semilogy(Tg,teff,'-',color='0.25',lw=6,alpha=0.18,label='observable valley signal = min of the two')
# curves
ax.semilogy(Tg,tval,'-',color='C3',lw=2.2,label=r'$\tau_{valley}$ : intervalley flip (this work + Kim/Wang)')
ax.semilogy(Tg,trec,'--',color='C0',lw=2.0,label=r'$\tau_{rec}$ : recombination (SCHEMATIC ~µs, type-II)')
# points
m=(Tp!=10)&(Tp!=77)
ax.semilogy(Tp[m],tvp[m],'o',ms=6.5,color='C3',label='this work (EPW)')
ax.semilogy([77],[10],'s',ms=10,color='k',label='Kim/Wang valley, 77 K')
ax.semilogy([10],[40000],'^',ms=11,color='k',mfc='white',label='Kim/Wang valley, 10 K (>40 µs)')
ax.semilogy([10],[1000],'D',ms=9,color='C0',label='Kim/Wang population(recomb), 10 K (~1 µs)')
ax.axvline(Tx,color='0.4',ls=':',lw=1)
ax.annotate('crossover\n~%d K'%round(Tx),xy=(Tx,1000),xytext=(Tx+33,5500),fontsize=8.2,color='0.3',
            arrowprops=dict(arrowstyle='->',color='0.4'))
ax.annotate('10 K: holes RECOMBINE (~1 µs)\nbefore flipping valley (40 µs)',xy=(10,1000),
            xytext=(46,26),fontsize=8,color='C0',arrowprops=dict(arrowstyle='->',color='C0'))
ax.annotate(r'RT: $\tau_{iv}$~1.5 ns $\ll$ $\tau_{rec}$'+'\n→ recomb. negligible,\n   valley flip is the limit',
            xy=(300,1.44),xytext=(150,3.0),fontsize=8,color='C1',
            arrowprops=dict(arrowstyle='->',color='C1'))
ax.set_xlabel('Temperature (K)'); ax.set_ylabel('lifetime  (ns)')
ax.set_xlim(0,410); ax.set_ylim(0.7,4e5)
ax.legend(fontsize=6.8,loc='upper right',framealpha=0.95)
ax.set_title('Valley signal = the faster of two clocks (recombination vs intervalley flip)\n'
             r'cryo: $\tau_{rec}$ limits  •  RT: $\tau_{valley}$ limits',fontsize=10)
fig.tight_layout(); fig.savefig('lifetime_regimes.png',dpi=180)
print('saved lifetime_regimes.png ; crossover ~%.0f K'%Tx)
