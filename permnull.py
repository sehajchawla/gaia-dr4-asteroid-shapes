"""Permutation null test (non-Gaussian check of the sphere simulations).
For every object with rho_med >= 0.35 px: fit a sphere to the real data with its own fractional floor, shuffle the
standardized sphere residuals among the transits, rebuild the data and refit with the same procedure as shapefit3.py.
Two shuffles per object. Output: permnull.csv."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shapefit3 as S
from multiprocessing import Pool
C=pd.read_csv('catalog3.csv').set_index('number_mp')
def run(a):
    num,seed=a
    o=S.T[S.T.number_mp==num].sort_values('ep'); P=C.loc[num,'P_h']/24
    t=o.ep.values-o.Delta.values/S.C_AU_D; U=S.scan_vectors(o); D=o.Delta.values; g=1/(D*S.AU)/S.PIX
    y=o.rho.values.copy(); e=o.rho_err.values; G=o.g.values
    cf=np.polyfit(G,np.log(e),1) if np.ptp(G)>0.3 else [0,np.log(np.median(e))]
    sig0=np.exp(np.polyval(cf,G)); R0=np.median(y/g); rng=np.random.default_rng(num*7919+seed)
    # sphere-fit floor of the real data
    for f in np.linspace(0,0.6,601):
        s=np.sqrt(sig0**2+(f*R0*g)**2); sa=np.sum(y*g/s**2)/np.sum(g*g/s**2)
        if np.sum(((y-sa*g)/s)**2)/max(len(y)-1,1)<=1: break
    eps=(y-sa*g)/s; y=np.abs(sa*g+s*rng.permutation(eps))
    f=0.08; sig=np.sqrt(sig0**2+(f*R0*g)**2)
    best,arg=S.grid_search(y,sig,t,U,P,g); r=S.refine([arg[i] for i in np.argsort(best)[:6]],y,sig,t,U,P,g)
    for _ in range(3):
        m=S.model(r.x,t,U,P,g); dof=max(len(y)-6,1)
        for f in np.linspace(0,0.6,601):
            if np.sum((y-m)**2/(sig0**2+(f*R0*g)**2))/dof<=1: break
        sig=np.sqrt(sig0**2+(f*R0*g)**2); best,arg=S.grid_search(y,sig,t,U,P,g)
        r=S.refine([tuple(r.x)]+[arg[i] for i in np.argsort(best)[:4]],y,sig,t,U,P,g)
    chi_e=2*r.cost; sa=np.sum(y*g/sig**2)/np.sum(g*g/sig**2); chi_s=np.sum(((y-sa*g)/sig)**2)
    from scipy.stats import kurtosis
    return dict(number_mp=num,seed=seed,dchi2=chi_s-chi_e,ba=r.x[1],floor=f,kurt=kurtosis(eps),n=len(y))
if __name__=='__main__':
    sel=C[(C.rho_med>=0.35)].index.tolist()
    jobs=[(n,s) for s in (1,2) for n in sel]
    with Pool(4) as p: out=p.map(run,jobs,chunksize=4)
    pd.DataFrame(out).to_csv('permnull.csv',index=False); print('done',len(out))
