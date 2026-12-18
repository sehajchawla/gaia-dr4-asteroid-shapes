"""Forward-model check: is the radius of an equivalent Lommel-Seeliger sphere (matched by the second moment of the along-scan profile,
the regime of marginally resolved images) equal to the support function h(u_AL) of a Lommel-Seeliger ellipsoid at Gaia phase angles?
Random orientations, b/a in [0.45,0.95], c/b in [0.6,1], Sun 40-140 deg from the scan direction."""
import numpy as np
rng=np.random.default_rng(3)
N=500; xs=np.linspace(-1.2,1.2,N); X,Y=np.meshgrid(xs,xs,indexing='ij')  # X = AL, Y = AC; viewer along +z
def render(A, sun):
    # ellipsoid x^T A x = 1 ; ray from (X,Y,+inf) along -z: solve for z (front, largest)
    a=A[2,2]; b=2*(A[0,2]*X+A[1,2]*Y); c=A[0,0]*X**2+A[1,1]*Y**2+2*A[0,1]*X*Y-1
    disc=b*b-4*a*c; m=disc>0; z=np.where(m,(-b+np.sqrt(np.clip(disc,0,None)))/(2*a),0)
    P=np.stack([X,Y,z],-1); n=P@A; n/=np.linalg.norm(n,axis=-1)[...,None]
    mu=n[...,2]; mu0=n@sun; I=np.where(m&(mu>0)&(mu0>0), mu0/(mu0+mu),0.)
    return I.sum(1)  # AL profile
def var(p): w=p/p.sum(); c=(w*xs).sum(); return (w*(xs-c)**2).sum()
def sundir(alpha,az): return np.array([np.sin(alpha)*np.cos(az), np.sin(alpha)*np.sin(az), np.cos(alpha)])
res=[]
for alpha in np.radians([0,10,20,30]):
  rr=[]
  for k in range(150):
    az=rng.uniform(np.radians(40),np.radians(140))*rng.choice([-1,1])  # sun azimuth from AL axis, keep >40 deg as in the paper
    ax=np.array([1.0,rng.uniform(0.45,0.95),0]); ax[2]=ax[1]*rng.uniform(0.6,1.0); ax*=0.8
    Q,_=np.linalg.qr(rng.normal(size=(3,3))); A=Q@np.diag(1/ax**2)@Q.T
    s=sundir(alpha,az)
    v_e=var(render(A,s)); v_s=var(render(np.eye(3)/0.8**2,s))/0.8**2  # sphere k(alpha,az) per unit R^2
    Rimp=np.sqrt(v_e/v_s); h=np.sqrt(np.linalg.inv(A)[0,0])  # support along x: sqrt(u^T A^-1 u)
    rr.append(Rimp/h)
  rr=np.array(rr); print('alpha %2d deg: R_implied/h median %.4f  rms-dev %.4f  5-95%% %.3f-%.3f'%(round(np.degrees(alpha)),np.median(rr),np.sqrt(((rr-1)**2).mean()),*np.percentile(rr,[5,95])))
