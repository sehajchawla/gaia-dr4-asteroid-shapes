import pandas as pd, numpy as np, glob, os
C=pd.read_csv('catalog3.csv'); out=[]
def p(*a): s=' '.join(str(x) for x in a); print(s); out.append(s)
p('N',len(C),'size_ok',C.size_ok.sum(),'sig',C.significant.sum(),'shape_ok',C.shape_ok.sum())
p('Deq range size_ok',C[C.size_ok].D_eq.min(),C[C.size_ok].D_eq.max(), 'median',C[C.size_ok].D_eq.median())
p('rho_med median',C.rho_med.median(),'n median',C.n.median(),'transits',C.n.sum())
S=C[C.D_SPHERE.notna()]
r=S.D_eq/S.D_SPHERE; z=(S.D_eq-S.D_SPHERE)/np.hypot(S.e_Deq_cal,S.e_D_SPHERE)
p('SPHERE N',len(S),'med',r.median().round(3),'rms',np.sqrt(((r-1)**2).mean()).round(3),'MAD',np.median(abs(r-r.median())).round(3),'chi2/N cal',(z**2).mean().round(2))
rs=S.D_sph/S.D_SPHERE; p('Dsph rms',np.sqrt(((rs-1)**2).mean()).round(3),'med',rs.median().round(3))
m=S.ca_SPHERE.notna(); p('c/a N',m.sum(),'r',np.corrcoef(S.ca[m],S.ca_SPHERE[m])[0,1].round(3),'rms',np.sqrt(((S.ca[m]-S.ca_SPHERE[m])**2).mean()).round(3),'medoff',(S.ca[m]-S.ca_SPHERE[m]).median().round(3))
for _,x in S.assign(r=r).sort_values('r').iterrows(): p(f"  {x['name']:12s} {x.r:.3f} rho={x.rho_med:.2f} sig={x.significant}")
# thermal
T=C[C.size_ok & C.D_w.notna()]
p('thermal N',len(T),'median ratio',(T.D_eq/T.D_w).median().round(3))
for lo,hi in [(0,0.08),(0.08,0.15),(0.15,0.3),(0.3,1)]:
  t=T[(T.pV>=lo)&(T.pV<hi)]; p(f' pV {lo}-{hi} N={len(t)} med={(t.D_eq/t.D_w).median():.3f} ')
TS=S[S.pV.notna()]; p(' SPHERE dark(pV<0.1)',(TS.D_eq/TS.D_SPHERE)[TS.pV<0.1].median().round(3),(TS.pV<0.1).sum(),'bright',(TS.D_eq/TS.D_SPHERE)[TS.pV>=0.1].median().round(3),(TS.pV>=0.1).sum())
# poles
G=C[C.significant]
for lab,sel in [('rho<0.35',G.rho_med<0.35),('0.35-0.5',(G.rho_med>=0.35)&(G.rho_med<0.5)),('>=0.5',G.rho_med>=0.5),('shape_ok',G.shape_ok)]:
  g=G[sel]; p(f'poles {lab}: N={len(g)} LCDB n={g.sep_LCDB.notna().sum()} med={g.sep_LCDB.median():.1f} f<20={ (g.sep_LCDB<20).mean():.2f}  D23 n={g.sep_D23.notna().sum()} med={g.sep_D23.median():.1f}  DR4 n={g.sep_DR4.notna().sum()} med={g.sep_DR4.median():.1f}')
g=G[G.shape_ok]
for ps in ['LCDB','DR4']:
  h=g[g.P_source==ps]; p(f' shape_ok P_source={ps} N={len(h)} sepLCDB med={h.sep_LCDB.median():.1f} sepDR4 med={h.sep_DR4.median():.1f}')
p(' no lit pole (LCDB & D23 nan) shape_ok:', ', '.join(g[g.sep_LCDB.isna()&g.sep_D23.isna()].name.astype(str)))
d=g[g.sep_DR4>40]; p(' DR4 disagree >40 shape_ok:'); 
for _,x in d.iterrows(): p(f"   {x['name']} sepDR4={x.sep_DR4:.0f} mirror={x.sep_DR4_mirror:.0f} sepLCDB={x.sep_LCDB:.0f} dchi2_mirror={x.dchi2_mirror:.0f} dchi2_opp={x.dchi2_opp:.0f}")
m=g.ba_DR4.notna(); p(' b/a vs DR4 N',m.sum(),'r',np.corrcoef(g.ba[m],g.ba_DR4[m])[0,1].round(3),'medoff',(g.ba[m]-g.ba_DR4[m]).median().round(3))
p(' sense: dchi2_opp<9 frac',(g.dchi2_opp<9).mean().round(2),' dchi2_mirror<9 frac(of non-nan)',(g.dchi2_mirror.dropna()<9).mean().round(2))
p(' most elongated shape_ok:'); 
for _,x in g.sort_values('ba').head(8).iterrows(): p(f"   {x['name']} b/a={x.ba:.2f}+-{x.e_ba:.2f} c/a={x.ca:.2f} rho={x.rho_med:.2f}")
B=C[C.dr4_astrometric_binary_cand==True] if 'dr4_astrometric_binary_cand' in C else C.iloc[:0]
p(' binary cands:',len(B),', '.join(f"{a}({s})" for a,s in zip(B.name,B.size_ok)))
open('stats3.txt','w').write('\n'.join(out)+'\n')

# ---------------- further numbers quoted in the paper ----------------
from geom import REQ2ECL
def ev(l, b): l, b = np.radians(l), np.radians(b); return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]
def asep(v1, v2): return np.degrees(np.arccos(np.clip(np.abs((v1 * v2).sum(-1)), 0, 1)))
p('--- calibration and reliability')
p('s_rho by bin', C.groupby(pd.cut(C.rho_med, [0, 0.25, 0.35, 0.5, 10])).s_rho.max().round(3).to_dict())
T_ = C[C.size_ok]
for lo, hi in [(0.25, 0.35), (0.35, 0.5), (0.5, 10)]:
    t = T_[(T_.rho_med >= lo) & (T_.rho_med < hi)]; p(f' size_ok rho {lo}-{hi}: N={len(t)} median e_cal/D={np.median(t.e_Deq_cal / t.D_eq):.3f}')
S = C[C.D_SPHERE.notna()]; r = S.D_eq / S.D_SPHERE
for nm in ('kleopatra', 'kalliope'):
    x = S[S.name == nm].iloc[0]; p(f' {nm} ratio {x.D_eq / x.D_SPHERE:.3f} sig={x.significant}')
k = ~S.name.isin(['kleopatra']); p(' SPHERE rms without Kleopatra %.3f' % np.sqrt(((r[k] - 1) ** 2).mean()))
for lab, kk in (('sig', S.significant), ('nonsig', ~S.significant)):
    rr = r[kk]; p(f' SPHERE {lab} N={kk.sum()} rms={np.sqrt(((rr - 1) ** 2).mean()):.3f}')
for col in ('D_w', 'D_a'):
    s = S[S[col].notna()]; p(f' same-subset {col} N={len(s)} gaia rms {np.sqrt(((s.D_eq / s.D_SPHERE - 1) ** 2).mean()):.3f} thermal rms {np.sqrt(((s[col] / s.D_SPHERE - 1) ** 2).mean()):.3f}')
p('--- thermal: albedo x rho (size_ok); bins pV <0.06, 0.06-0.15, >=0.15')
for col, pv in (('D_w', 'pV'), ('D_a', 'pV_a')):
    t0 = T_[T_[col].notna()]; p(f' {col} all N={len(t0)} median {np.median(t0.D_eq / t0[col]):.3f}')
    for lo, hi in ((0.25, 0.4), (0.4, 10), (0.25, 10)):
        t = t0[(t0.rho_med >= lo) & (t0.rho_med < hi)]; rr = t.D_eq / t[col]
        p(f'  rho {lo}-{hi}: ' + '  '.join('%.3f(%d)' % (rr[(t[pv] >= a) & (t[pv] < b)].median(), ((t[pv] >= a) & (t[pv] < b)).sum()) for a, b in ((0, .06), (.06, .15), (.15, 1))))
V = S[S.pV.notna()]
p(' SPHERE Gaia/SPHERE by NEOWISE pV: ' + '  '.join('%.3f(%d)' % ((V.D_eq / V.D_SPHERE)[(V.pV >= a) & (V.pV < b)].median(), ((V.pV >= a) & (V.pV < b)).sum()) for a, b in ((0, .06), (.06, .15), (.15, 1))))
p(' SPHERE NEOWISE/SPHERE by pV: ' + '  '.join('%.3f' % (V.D_w / V.D_SPHERE)[(V.pV >= a) & (V.pV < b)].median() for a, b in ((0, .06), (.06, .15), (.15, 1))))
p('--- significance')
N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null3_*.csv'))]); N = N[N.number_mp.isin(C.number_mp)]
p(' null fits', len(N), 'median b/a %.2f' % N.ba.median())
for lo, hi in [(0, 0.25), (0.25, 0.35), (0.35, 0.5), (0.5, 10)]:
    p(f'  null rho {lo}-{hi}: median b/a {N[(N.rho_med >= lo) & (N.rho_med < hi)].ba.median():.2f}')
p(' bins:', C.groupby(['rbin', 'nbin']).agg(N=('n', 'size'), M=('n_null_bin', 'first'), sig=('significant', 'sum')).to_dict('index'))
g = C[C.shape_ok]; p(' shape_ok fap max %.4f, n<35: %d' % (g.fap.max(), (g.n < 35).sum()))
p('--- injections (FAP 0.002 threshold of the object bin)')
I = pd.read_csv('inj3_1.csv'); I = I[I.number_mp.isin(C.number_mp)].copy()
I['psep'] = asep(ev(I.lam, I.bet), ev(I.lam_true, I.bet_true)); I['sig'] = I.dchi2 > I.number_mp.map(C.set_index('number_mp').thr_002)
for lo, hi in [(0, 0.25), (0.25, 0.35), (0.35, 0.5), (0.5, 10)]:
    k = (I.rho_med >= lo) & (I.rho_med < hi); s = k & I.sig
    p(f' rho {lo}-{hi}: N={k.sum()} det={I.sig[k].mean():.2f} pole_med={I.psep[s].median():.1f} ba_rms={np.sqrt(((I.ba[s] - I.ba_true[s]) ** 2).mean()):.3f} ba_bias={np.median(I.ba[s] - I.ba_true[s]):+.3f} ca_rms={np.sqrt(((I.ca[s] - I.ca_true[s]) ** 2).mean()):.3f} D_rms={np.sqrt(((I.D_eq[s] / I.Deq_true[s] - 1) ** 2).mean()):.3f} D_bias={np.median(I.D_eq[s] / I.Deq_true[s]) - 1:+.3f}')
    for a, b in ((0, 0.7), (0.7, 1)):
        kk = k & (I.ba_true >= a) & (I.ba_true < b); p(f'    ba_true {a}-{b}: det={I.sig[kk].mean():.2f}')
p('--- smear refit (SPHERE objects)')
A = pd.read_csv('fits3.csv').set_index('number_mp'); B = pd.read_csv('fits3_smear.csv').set_index('number_mp'); A = A.loc[B.index]
rr = B.D_eq / A.D_eq; p(' D change median %.4f max %.4f; pole shift median %.1f' % (rr.median() - 1, (rr - 1).abs().max(), np.median(asep(ev(A.lam, A.bet), ev(B.lam, B.bet)))))
q = B.D_eq / C.set_index('number_mp').loc[B.index].D_SPHERE; p(' SPHERE after smear correction: median %.3f rms %.3f' % (q.median(), np.sqrt(((q - 1) ** 2).mean())))
p('--- transits')
TT = pd.read_csv('transits_with_radius.csv'); a_ = TT[TT.type == 3]; d_ = np.degrees(a_.alpha)
p(' rate median %.1f, 5-95%% %.1f-%.1f mas/s' % (a_.rate_mas_s.median(), *a_.rate_mas_s.quantile([.05, .95])))
p(' phase 5/50/95 %s; alpha<10 for rho_med>0.5 objects: %.4f' % (d_.quantile([.05, .5, .95]).round(1).tolist(), (d_[a_.number_mp.isin(C[C.rho_med > 0.5].number_mp)] < 10).mean()))
p('--- poles')
def dawn(nm, ra, de):
    v = (REQ2ECL @ ev(ra, de)[0])[None]; x = C[C.name == nm].iloc[0]; return asep(ev(x.lam, x.bet), v)[0]
p(' Dawn separation Ceres %.1f Vesta %.1f' % (dawn('ceres', 291.42, 66.76), dawn('vesta', 309.03, 42.23)))
L = pd.read_csv('lcdb_sidereal.csv').set_index('number_mp')
g = C[C.shape_ok & C.sep_LCDB.notna()].copy(); g['pref'] = g.number_mp.map(L.pole_ref); g['pcls'] = g.number_mp.map(L.pole_class)
p(' shape_ok LCDB ref classes (0 AO/spacecraft, 1 other, 2 Gaia):', g.pcls.value_counts().to_dict(), ' median sep by class:', g.groupby('pcls').sep_LCDB.median().round(1).to_dict())
p(' ref authors:', g.pref.str.split().str[0].value_counts().head(8).to_dict())
rng = np.random.default_rng(0)
def rand_med(df, cols):
    out = []
    for _, x in df.iterrows():
        v = rng.normal(size=(200, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        ss = [asep(v, ev(x[c1], x[c2])) for c1, c2 in cols if np.isfinite(x[c1])]
        out.append(np.min(ss, axis=0))
    return np.median(np.concatenate(out))
gl = g.join(L[['L1', 'B1', 'L2', 'B2', 'L3', 'B3', 'L4', 'B4']], on='number_mp')
p(' random-axis median vs LCDB pole sets: %.1f' % rand_med(gl, [('L1', 'B1'), ('L2', 'B2'), ('L3', 'B3'), ('L4', 'B4')]))
SP = pd.read_csv('spins_full.csv').drop_duplicates('number_mp').set_index('number_mp')
gd = C[C.shape_ok & C.sep_DR4.notna()].join(SP[['pole_long', 'pole_lat', 'pole_long2', 'pole_lat2']], on='number_mp')
p(' random-axis median vs DR4 pole sets: %.1f' % rand_med(gd, [('pole_long', 'pole_lat'), ('pole_long2', 'pole_lat2')]))
p(' shape_ok DR4-period objects: N=%d median sepDR4 %.1f' % ((g0 := C[C.shape_ok & (C.P_source == 'DR4')]).shape[0], g0.sep_DR4.median()))
if os.path.exists('sensescan.csv'):
    D = pd.read_csv('sensescan.csv')
    p('--- sense scan: N=%d, best flips sense: %d, dchi2_opp<9 after scan %d (fixed P %d), median |dchi2_opp| change, median axis shift same sense %.1f'
      % (len(D), D.best_is_opp.sum(), (D.dchi2_opp_scan < 9).sum(), (D.dchi2_opp_fixed < 9).sum(), D.pole_shift_same.median()))
    for nm in ('ceres', 'vesta'): x = D[D.name == nm].iloc[0]; p(f'  {nm}: dchi2_opp fixed {x.dchi2_opp_fixed:.1f} scanned {x.dchi2_opp_scan:.1f}')
open('stats3.txt', 'w').write('\n'.join(out) + '\n')
