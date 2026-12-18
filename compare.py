import pandas as pd,numpy as np
def vz(f):
    L=[l for l in open(f) if not l.startswith('#') and l.strip()]
    hdr=L[0].rstrip('\n').split('\t'); rows=[l.rstrip('\n').split('\t') for l in L[3:]]
    return pd.DataFrame([r for r in rows if len(r)==len(hdr)],columns=hdr)
S=pd.read_csv('object_radii.csv'); S=S[(S.type==3)&(S.n>=5)]
V=vz('lit/J_A_A_654_A56.tsv'); V=V[V.Num.str.strip().str.isdigit()]; V['num']=V.Num.astype(int); V['D_v']=pd.to_numeric(V.D,errors='coerce'); V=V.dropna(subset=['D_v']).drop_duplicates('num')
W=vz('lit/J_ApJ_741_68.tsv'); W['num']=pd.to_numeric(W.MPC,errors='coerce'); W['D_w']=pd.to_numeric(W.Diam,errors='coerce'); W['pV']=pd.to_numeric(W.pV,errors='coerce'); W['eta']=pd.to_numeric(W.eta,errors='coerce'); W=W.dropna(subset=['num','D_w']).groupby('num').agg(D_w=('D_w','median'),pV=('pV','median'),eta=('eta','median')).reset_index()
A=vz('lit/J_PASJ_63_1117.tsv'); A['num']=pd.to_numeric(A.Num,errors='coerce'); A['D_a']=pd.to_numeric(A.Diam,errors='coerce'); A['pV_a']=pd.to_numeric(A.Alb,errors='coerce'); A=A.dropna(subset=['num','D_a']).drop_duplicates('num')[['num','D_a','pV_a']]
M=S.merge(V[['num','D_v','Class']],left_on='number_mp',right_on='num',how='left').drop(columns='num')
M=M.merge(W,left_on='number_mp',right_on='num',how='left').drop(columns='num').merge(A,left_on='number_mp',right_on='num',how='left').drop(columns='num')
M['D_gaia']=2*M.R_med
for k in ['D_v','D_w','D_a']:
    x=M.dropna(subset=[k]); r=x.D_gaia/x[k]
    print(f'{k}: N={len(x)} median Gaia/{k}={np.median(r):.3f}  robust scatter={1.4826*np.median(np.abs(r-np.median(r))):.3f}')
M.to_csv('merged.csv',index=False)
x=M.dropna(subset=['D_v']).sort_values('D_v',ascending=False)
print(x[['number_mp','name','n','D_gaia','D_v','D_w','D_a','Class']].round(1).head(42).to_string())
