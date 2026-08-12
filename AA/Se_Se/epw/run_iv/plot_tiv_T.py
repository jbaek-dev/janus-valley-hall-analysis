#!/usr/bin/env python3
# tau_iv(T) for AA Se_Se Janus bilayer (band 28 = hole carrier at K-VBM).
# Fit: single dominant intervalley (zone-corner) phonon, ABSORPTION-limited.
# Carrier sits at the VB edge -> phonon emission has no final-state phase space,
# so only absorption contributes: Gamma(T) = Im[Sigma] = A / (exp(hw/kT) - 1).
# -> Gamma -> 0 (tau -> inf) as T -> 0  ==> reconnects with cryogenic-us regime.
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- data: g90 patch, degaussw=0.01, band 28 (Im[Sigma] in meV) ---
T  = np.array([25,50,100,150,200,250,300,350,400], float)
Im = np.array([6.9999e-7,5.8751e-6,3.7508e-5,8.2144e-5,1.3052e-4,
               1.7977e-4,2.2891e-4,2.7763e-4,3.2586e-4])
HBAR = 0.6582119          # meV*ps
kB   = 0.0861733          # meV/K
tau  = HBAR/(2*Im)/1e3    # ns
Gam  = 1.0/tau            # ns^-1
tau_rt = (1.511+1.505)/2  # grid-converged RT (g120,g150), band 28

# --- fit on T>=50K (25K is below the smearing noise floor) ---
mask = T>=50
def model(Tt,A,w): return A/(np.exp(w/(kB*Tt))-1.0)
def gridfit(Tm,Imm):           # log-space 2-param least squares (no scipy needed)
    L=np.log(Imm); best=None
    for w in np.linspace(5.0,40.0,7001):
        f=1.0/(np.exp(w/(kB*Tm))-1.0); lnA=np.mean(L-np.log(f))
        r=np.sum((L-lnA-np.log(f))**2)
        if best is None or r<best[0]: best=(r,np.exp(lnA),w)
    return best[1],best[2],best[0]
try:
    from scipy.optimize import curve_fit
    (A,w),_=curve_fit(model,T[mask],Im[mask],p0=[2e-4,15.0],
                      sigma=Im[mask],absolute_sigma=False,maxfev=40000)
    how="scipy curve_fit (T>=50K, rel-weighted)"
except Exception:
    A,w,_=gridfit(T[mask],Im[mask]); how="numpy log-space grid fit (T>=50K)"
w_cm=w*8.06554

print("FIT:",how)
print("  A = %.4e meV ,  hbar*omega = %.2f meV = %.1f cm^-1"%(A,w,w_cm))
print("  (interp. K-point phonons ~ 87,104,132,147,154,171 cm^-1 -> fit = lowest zone-corner modes)")
print("\n  T(K)  tau_iv(ns)  tau_valley(ns)   Im_meas     Im_fit")
for i in range(len(T)):
    print("  %5.0f  %9.2f  %12.2f   %.3e  %.3e"%(T[i],tau[i],tau[i]/2,Im[i],model(T[i],A,w)))

# --- figure ---
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11.2,4.6))
Tg=np.linspace(25,400,500); taufit=HBAR/(2*model(Tg,A,w))/1e3

# (a) tau_iv vs T
ax1.semilogy(T[mask],tau[mask],'o',ms=7,color='C0',label='this work (EPW, band 28)')
ax1.semilogy(T[~mask],tau[~mask],'o',ms=7,mfc='white',mec='C0',label='25 K (noise-floor, approx.)')
ax1.semilogy(Tg,taufit,'-',color='C0',lw=1.6,
             label=r'fit $1/\tau\propto n_B(\hbar\omega)$, $\hbar\omega$=%.0f meV'%w)
ax1.semilogy([300],[tau_rt],'s',ms=9,color='C3',label='RT grid-conv (g120/g150)')
ax1.semilogy([5],[2000],'*',ms=16,color='C2',label='resident hole, expt 5 K (Dey 2017)$^*$')
ax1.set_xlabel('Temperature (K)'); ax1.set_ylabel(r'$\tau_{iv}$  (ns)')
ax1.set_xlim(0,410); ax1.set_ylim(0.3,4000)
ax1.set_title('(a)  intervalley hole valley lifetime')
ax1.legend(fontsize=7,loc='upper right',framealpha=0.9)
ax1.annotate(r'RT $\tau_{iv}\!\approx\!1.5$ ns',xy=(300,1.5),xytext=(120,0.55),
             arrowprops=dict(arrowstyle='->',color='C3'),fontsize=8,color='C3')
ax1.text(0.03,0.05,r'$^*$different observable, shown for scale',
         transform=ax1.transAxes,fontsize=6.5,color='C2')

# (b) Arrhenius
ax2.semilogy(1000.0/T[mask],Gam[mask],'o',color='C0',label='this work')
ax2.semilogy(1000.0/T[~mask],Gam[~mask],'o',mfc='white',mec='C0',label='25 K (approx.)')
ax2.semilogy(1000.0/Tg,1.0/taufit,'-',color='C0',lw=1.6,label='single-phonon fit')
ax2.set_xlabel(r'1000/T  (K$^{-1}$)'); ax2.set_ylabel(r'$1/\tau_{iv}$  (ns$^{-1}$)')
ax2.set_title('(b)  Arrhenius: one zone-corner phonon')
ax2.legend(fontsize=8,loc='upper right')
ax2.text(0.04,0.18,r'$\hbar\omega\approx%.0f$ meV ($%.0f$ cm$^{-1}$)'%(w,w_cm)+
         '\nabsorption-limited\n(carrier at VB edge)',
         transform=ax2.transAxes,fontsize=8.5,va='top')

fig.tight_layout()
out="/lus/eagle/projects/Janus_TMDC_GPU/jbaek27/Janus_TMDC/qe/AA/Se_Se/epw/run_iv/tiv_T_fit.png"
fig.savefig(out,dpi=180); print("\nsaved:",out)
