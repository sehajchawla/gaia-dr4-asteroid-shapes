"""Numbers for the systematics checks (Sect. 3.3), the robustness of the significance count, the sense of rotation
against the reference poles, the fractional floor, the binary candidates and the large disks -> stats4.json.
Run after final_catalog3.py; fill_paper.py reads the output."""
import glob, json, numpy as np, pandas as pd

out = {}
C = pd.read_csv('catalog3.csv')
T = pd.read_csv('transits_with_radius.csv')
T = T[T.number_mp.isin(C.number_mp)].copy()
T['rho_med'] = T.number_mp.map(C.set_index('number_mp').rho_med)
T['q'] = T.R_km / T.groupby('number_mp').R_km.transform('median')


def fe_slope(d, x):
    """Slope of q on x with a separate intercept for each object, and its standard error."""
    d = d[d[x].notna() & d.q.notna()]
    xd = d[x] - d.groupby('number_mp')[x].transform('mean'); yd = d.q - d.groupby('number_mp').q.transform('mean')
    b = (xd * yd).sum() / (xd * xd).sum(); res = yd - b * xd
    se = np.sqrt((res ** 2).sum() / (len(d) - d.number_mp.nunique() - 1) / (xd * xd).sum())
    return b, se


# --- Sect. 3.3: smear, phase angle, magnitude, scan-Sun angle, for objects with rho_med > 0.5 pixel
B = T[T.rho_med > 0.5].copy(); B['alpha_deg'] = np.degrees(B.alpha)
out['sys_nobj'] = int(B.number_mp.nunique()); out['sys_ntr'] = int(len(B))
qs = B[B.smear_al.notna()].groupby(pd.qcut(B.smear_al, 5), observed=True).q.median()
out['smear_q_lo'], out['smear_q_hi'] = float(qs.min()), float(qs.max())
b, se = fe_slope(B, 'smear_al'); out['smear_slope'], out['smear_slope_e'] = 100 * b, 100 * se
ph = B.groupby(pd.cut(B.alpha_deg, [10, 15, 20, 25, 30]), observed=True).q.median()
out['phase_bins'] = [float(x) for x in ph.values]
b, se = fe_slope(B, 'alpha_deg'); out['phase_slope'], out['phase_slope_e'] = 100 * b, 100 * se
b, se = fe_slope(B, 'g'); out['mag_slope'], out['mag_slope_e'] = 100 * b, 100 * se
out['G_min'], out['G_max'] = float(B.g.min()), float(B.g.max())  # range of the regression sample
# angle between the scan direction and the direction to the Sun projected on the sky (Gaia position barycentric, au)
ra, de, pa = np.radians(T.ra.values), np.radians(T.dec.values), np.radians(T.pa_scan.values)
u = np.c_[np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]
N = np.c_[-np.sin(de) * np.cos(ra), -np.sin(de) * np.sin(ra), np.cos(de)]; E = np.c_[-np.sin(ra), np.cos(ra), np.zeros_like(ra)]
scan = np.cos(pa)[:, None] * N + np.sin(pa)[:, None] * E
s = -(T[['xg', 'yg', 'zg']].values + T.Delta.values[:, None] * u)
sp = s - (s * u).sum(1)[:, None] * u; sp /= np.linalg.norm(sp, axis=1)[:, None]
T['scan_sun'] = np.degrees(np.arccos(np.clip(np.abs((scan * sp).sum(1)), 0, 1)))
out['scan_sun_min'] = float(T.scan_sun.min())
B = T[T.rho_med > 0.5]
b, se = fe_slope(B, 'scan_sun'); out['scansun_slope'], out['scansun_slope_e'] = 100 * b, 100 * se

# --- significance: sensitivity of the count to the null fits
F = C.copy()
NL = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null3_*.csv'))]); NL = NL[NL.number_mp.isin(F.number_mp)]
RB = [0, 0.25, 0.35, 0.5, 10]; NB = [0, 35, 10000]


def count(Nn, parent=False):
    Fb = pd.DataFrame({'rb': pd.cut(F.rho_med, RB, labels=False), 'nb': pd.cut(F.n, NB, labels=False, right=False), 'd': F.dchi2})
    if parent:
        m = Fb.set_index(F.number_mp); rb, nb = Nn.number_mp.map(m.rb), Nn.number_mp.map(m.nb)
    else:
        rb, nb = pd.cut(Nn.rho_med, RB, labels=False), pd.cut(Nn.n, NB, labels=False, right=False)
    tot = 0
    for (r, n), g in Fb.groupby(['rb', 'nb']):
        d = np.sort(Nn.dchi2[(rb == r) & (nb == n)].dropna().values)
        if len(d) == 0: continue
        k = len(d) - np.searchsorted(d, g.d.values, 'left'); tot += int(((k + 1) / (len(d) + 1) <= 0.002).sum())
    return tot


out['nsig_parent'] = count(NL, parent=True)
rng = np.random.default_rng(20261218); grp = dict(tuple(NL.groupby('number_mp'))); ids = np.array(sorted(grp))
bs = [count(pd.concat([grp[i] for i in rng.choice(ids, len(ids))])) for _ in range(200)]
out['nsig_boot_lo'], out['nsig_boot_hi'] = [float(x) for x in np.percentile(bs, [16, 84])]

# --- sense of rotation against the reference poles (LCDB poles are given for right-handed rotation)
L = pd.read_csv('lcdb_sidereal.csv').drop_duplicates('number_mp').set_index('number_mp')
def vec(l, b): l, b = np.radians(l), np.radians(b); return np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
def both_senses(n):  # the reference lists antipodal poles (both senses of one axis), so it does not constrain the sense
    P = [vec(L.loc[n, 'L%d' % j], L.loc[n, 'B%d' % j]) for j in range(1, 5) if np.isfinite(L.loc[n, 'L%d' % j])]
    return any(P[i] @ P[j] < -0.95 for i in range(len(P)) for j in range(i + 1, len(P)))
S = C[C.shape_ok & (C.sep_LCDB < 30)].copy()
amb = S.number_mp.map(both_senses); out['sense_n_ambig'] = int(amb.sum())
out['sense_ambig_list'] = ['(%d) %s' % (r.number_mp, r['name'].title()) for _, r in S[amb].iterrows()]
S = S[~amb]; agree = []
for _, r in S.iterrows():
    k = vec(r.lam, r.bet); best = None
    for lc, bc in (('L1', 'B1'), ('L2', 'B2'), ('L3', 'B3'), ('L4', 'B4')):
        if np.isfinite(L.loc[r.number_mp, lc]):
            dot = float(k @ vec(L.loc[r.number_mp, lc], L.loc[r.number_mp, bc]))
            if best is None or abs(dot) > abs(best): best = dot
    agree.append(best > 0)
S['agree'] = agree
out['sense_n'] = int(len(S)); out['sense_agree'] = int(S.agree.sum())
for key, m in (('det', S.dchi2_opp_scan >= 15), ('und', (S.dchi2_opp_scan >= 0) & (S.dchi2_opp_scan < 15)), ('neg', S.dchi2_opp_scan < 0)):
    out['sense_%s_n' % key] = int(m.sum()); out['sense_%s_agree' % key] = int(S[m].agree.sum())
out['sense_det_disagree'] = ['(%d) %s' % (r.number_mp, r['name'].title()) for _, r in S[(S.dchi2_opp_scan >= 15) & ~S.agree].iterrows()]

# --- fractional floor at zero
Fz = C[C.sys_floor == 0]
out['floor0_n'] = int(len(Fz)); out['floor0_lt025'] = int((Fz.rho_med < 0.25).sum())
out['floor0_redchi2'] = float((Fz.chi2_ell / (Fz.n - 6)).median()); out['floor0_shape'] = int(Fz.shape_ok.sum())

# --- binary candidates in the shape sample: apparent diameters (mas)
Bc = C[C.shape_ok & (C.dr4_astrometric_binary_cand == True)]
out['bin_dmin_mas'] = float((2 * Bc.rho_med * 58.933).min()); out['bin_ba_lo'], out['bin_ba_hi'] = float(Bc.ba.min()), float(Bc.ba.max())

# --- disks larger than a pixel: SPHERE asteroids
Sp = C[C.D_SPHERE.notna() & (C.rho_med >= 1.0)]
q = Sp.D_eq / Sp.D_SPHERE
out['big_n'] = int(len(Sp)); out['big_med'] = float(q.median()); out['big_lo'], out['big_hi'] = float(q.min()), float(q.max())
out['big_list'] = {r['name']: float(r.D_eq / r.D_SPHERE) for _, r in Sp.iterrows()}

# --- smear refit: do the significant SPHERE objects stay significant, and how much do the axis ratios move?
SM = pd.read_csv('fits3_smear.csv').set_index('number_mp'); Cs = C.set_index('number_mp')
k = [n for n in SM.index if n in Cs.index and Cs.loc[n, 'significant']]
out['smear_nsig'] = len(k); out['smear_nstay'] = int((SM.loc[k, 'dchi2'] > Cs.loc[k, 'thr_002']).sum())
nk = [n for n in SM.index if n in Cs.index and not Cs.loc[n, 'significant']]
out['smear_ngain'] = int((SM.loc[nk, 'dchi2'] > Cs.loc[nk, 'thr_002']).sum())
dba = (SM.loc[k, 'ba'] - Cs.loc[k, 'ba']).abs(); dca = (SM.loc[k, 'ca'] - Cs.loc[k, 'ca']).abs()
out['smear_dba_med'], out['smear_dca_med'] = float(dba.median()), float(dca.median()); out['smear_dax_max'] = float(max(dba.max(), dca.max()))

# --- DR4 photometric-inversion quality flags (0 = reliable, per the DR4 data model) for the shape sample
SF = pd.read_csv('spins_full.csv').drop_duplicates('number_mp').set_index('number_mp')
g = C[C.shape_ok & C.sep_DR4.notna()].copy(); g['flag'] = g.number_mp.map(SF.phot_inversion_flags)
out['dr4f_n'] = int(len(g)); out['dr4f_n0'] = int((g.flag == 0).sum())
out['dr4f_med0'] = float(g[g.flag == 0].sep_DR4.median()); out['dr4f_med1'] = float(g[g.flag != 0].sep_DR4.median())
out['dr4f_flagged'] = {r['name']: int(r.flag) for _, r in g[g.flag != 0].iterrows()}

json.dump(out, open('stats4.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
