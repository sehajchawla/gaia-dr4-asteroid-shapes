import pandas as pd,numpy as np,glob,sys
sys.path.insert(0,'.'); from geom import geometry
PIX=58.933e-3/206264.806  # AL pixel in rad (assumed unit of angular_size)
AU=1.495978707e8
d=pd.concat(pd.read_csv(f) for f in glob.glob('obs/*.csv')).dropna(subset=['g','gr','ra','rho'])
ro=pd.read_csv('resolved_objects.csv').set_index('source_id')
out=[]
for sid,o in d.groupby('source_id'):
    o=o.sort_values('ep').copy()
    t,alpha,E,S,ageo=geometry(o)
    rD=10**((o.g-o.gr)/5)
    # recover Delta as in geometry()
    ra,de=np.radians(o.ra.values),np.radians(o.dec.values)
    u=np.c_[np.cos(de)*np.cos(ra),np.cos(de)*np.sin(ra),np.sin(de)]
    G=o[['xg','yg','zg']].values
    lo,hi=np.full(len(o),1e-3),np.full(len(o),300.)
    for _ in range(60):
        mid=(lo+hi)/2; f=mid*np.linalg.norm(G+mid[:,None]*u,axis=1)-rD.values; hi=np.where(f>0,mid,hi); lo=np.where(f>0,lo,mid)
    o['Delta']=(lo+hi)/2; o['R_km']=o.rho*PIX*o.Delta*AU; o['eR_km']=o.rho_err*PIX*o.Delta*AU
    o['alpha_err']=np.degrees(np.abs(ageo-o.alpha))
    o['number_mp']=ro.loc[sid,'number_mp']; o['name']=ro.loc[sid,'name']; o['type']=ro.loc[sid,'type']
    out.append(o)
T=pd.concat(out); T.to_csv('transits_with_radius.csv',index=False)
good=T[T.rho>5*T.rho_err]
S=good.groupby(['source_id','number_mp','name','type']).agg(n=('R_km','size'),R_med=('R_km','median'),R_mad=('R_km',lambda x:1.4826*np.median(np.abs(x-np.median(x)))),
   alpha_med=('alpha','median'),Delta_med=('Delta','median'),rho_med=('rho','median'),alpha_chk=('alpha_err','median')).reset_index()
S.to_csv('object_radii.csv',index=False)
print(len(S),'objects; geometry check median alpha error (deg):',T.alpha_err.median())
true={'iapetus':734.5,'enceladus':252.1,'titania':788.9,'oberon':761.4,'umbriel':584.7,'ariel':578.9,'miranda':235.8,'hyperion':135.0,'phoebe':106.5,'himalia':67.0,'titan':2574.7,'ganymede':2634.1}
m=S[S.type==2].copy(); m['R_true']=m.name.map(true); m['ratio']=m.R_med/m.R_true
print(m[['name','n','R_med','R_mad','R_true','ratio','alpha_med','rho_med']].round(3).to_string())
