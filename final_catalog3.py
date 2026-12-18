"""Assemble the revised catalogue (fits3.csv + sphere simulations null3_*.csv) with literature comparisons.

Significance is calibrated per bin of median apparent radius and number of transits, because the tail of the
null distribution depends on both. FAP = (number of bin nulls with dchi2 >= observed + 1) / (N_bin + 1).
An object is significantly non-spherical if FAP <= 0.002. Every bin has at least 499 simulations, so that this
threshold can be reached everywhere. thr_002 is the same rule expressed as a dchi2 threshold: an object is
significant exactly when its dchi2 exceeds thr_002 (the (K+1)-th largest null value of the bin, K = floor(0.002 (M+1)) - 1).
Null fits are binned by their own simulated rho_med and n.
"""
import numpy as np, pandas as pd, glob, os
exec(open('compare.py').read().split("S=pd.read_csv")[0])  # vz()

RB = [0, 0.25, 0.35, 0.5, 10]; NB = [0, 35, 10000]
F = pd.read_csv('fits3.csv')
F = F[F.get('error', pd.Series(index=F.index, dtype=object)).isna()].drop(columns=['error'], errors='ignore')
F = F[F.r_helio < 8].copy()  # drop trans-Neptunian objects and Centaurs: asteroids, Hildas and Jupiter Trojans remain
N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null3_*.csv'))])
N = N[N.number_mp.isin(F.number_mp)]
for X in (F, N):
    X['rbin'] = pd.cut(X.rho_med, RB, labels=False); X['nbin'] = pd.cut(X.n, NB, labels=False, right=False)
FAPMAX = 0.002
F['fap'] = np.nan; F['thr_max'] = np.nan; F['thr_002'] = np.nan; F['n_null_bin'] = 0
exp_B = 0.0
for (rb, nb), idx in F.groupby(['rbin', 'nbin']).groups.items():
    d = np.sort(N[(N.rbin == rb) & (N.nbin == nb)].dchi2.dropna().values)
    if len(d) == 0: continue
    obs = F.loc[idx, 'dchi2'].values
    F.loc[idx, 'fap'] = (len(d) - np.searchsorted(d, obs, side='left') + 1) / (len(d) + 1)
    K = int(np.floor(FAPMAX * (len(d) + 1))) - 1  # largest number of null values >= dchi2 that still gives FAP <= 0.002
    t002 = d[len(d) - 1 - K] if K >= 0 else np.inf; F.loc[idx, 'thr_max'] = d.max(); F.loc[idx, 'thr_002'] = t002; F.loc[idx, 'n_null_bin'] = len(d)
    # chance that a sphere reaches fap <= FAPMAX: floor(FAPMAX (M+1)) / (M+1)
    if len(d) < 499: print('WARNING: only %d simulations in bin' % len(d), (rb, nb), '- FAP <= 0.002 cannot be reached there; run more null seeds')
    exp_B += len(idx) * np.floor(FAPMAX * (len(d) + 1)) / (len(d) + 1)
F['significant'] = F.fap <= FAPMAX
assert (F.significant == (F.dchi2 > F.thr_002)).all()
# a fitted parameter at a bound of the search: scale a, or b/a or c/b at their lower bounds (0.2, 0.15); c/b = 1 is allowed
F['at_bound'] = np.isclose(F.a, 1, rtol=1e-3) | np.isclose(F.a, 5000, rtol=1e-3) | np.isclose(F.ba, 0.2, rtol=1e-3) | np.isclose(F.cb, 0.15, rtol=1e-3)
print('nulls used:', len(N), ' expected false detections: %.2f' % exp_B)


def vec(l, b): l, b = np.radians(l), np.radians(b); return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]
def axsep(l1, b1, l2, b2): return np.degrees(np.arccos(np.clip(np.abs((vec(l1, b1) * vec(l2, b2)).sum(1)), 0, 1)))


C = vz('lit/J_A_A_675_A24.tsv'); C['num'] = pd.to_numeric(C.Number, errors='coerce')
for c in ['lambda1', 'beta1', 'lambda2', 'beta2']: C[c] = pd.to_numeric(C[c], errors='coerce')
C = C.dropna(subset=['num', 'lambda1']).drop_duplicates('num').set_index('num').reindex(F.number_mp)
F['sep_D23'] = np.fmin(axsep(F.lam.values, F.bet.values, C.lambda1.values, C.beta1.values),
                       axsep(F.lam.values, F.bet.values, C.lambda2.fillna(C.lambda1).values, C.beta2.fillna(C.beta1).values))
SP = pd.read_csv('spins_full.csv').drop_duplicates('number_mp').set_index('number_mp').reindex(F.number_mp)
F['P_DR4'] = SP.spin_period.abs().values
F['sep_DR4'] = np.fmin(axsep(F.lam.values, F.bet.values, SP.pole_long.values, SP.pole_lat.values),
                       axsep(F.lam.values, F.bet.values, SP.pole_long2.fillna(SP.pole_long).values, SP.pole_lat2.fillna(SP.pole_lat).values))
# DR4 pole relative to the mirror (lambda+180, beta) of our axis
F['sep_DR4_mirror'] = np.fmin(axsep((F.lam + 180).values, F.bet.values, SP.pole_long.values, SP.pole_lat.values),
                              axsep((F.lam + 180).values, F.bet.values, SP.pole_long2.fillna(SP.pole_long).values, SP.pole_lat2.fillna(SP.pole_lat).values))
F['ba_DR4'] = SP.ba_ratio.values
Lp = pd.read_csv('lcdb_sidereal.csv').set_index('number_mp').reindex(F.number_mp)
F['P_LCDB'] = Lp.P_sid_h.values; F['ref_LCDB'] = Lp.ref.values
F['ref_LCDB_pole'] = Lp.pole_ref.values; F['class_LCDB_pole'] = Lp.pole_class.values  # 0 AO/spacecraft, 1 other, 2 Gaia photometry
PP = [('L%d' % i, 'B%d' % i) for i in (1, 2, 3, 4)]  # up to four alternative poles per reference
F['sep_LCDB'] = np.nanmin(np.vstack([axsep(F.lam.values, F.bet.values, Lp[lc].values, Lp[bc].values) for lc, bc in PP]), axis=0)
F['n_LCDB_poles'] = sum(Lp[lc].notna().astype(int) for lc, _ in PP).values
# drift of the DR4 period relative to the LCDB period over the DR4 baseline (rotations)
F['drift_rot'] = np.abs(1 / F.P_DR4 - 1 / F.P_LCDB) * 2000 * 24
M = pd.read_csv('merged.csv')[['number_mp', 'D_w', 'pV', 'eta', 'D_a', 'pV_a']].drop_duplicates('number_mp')
F = F.merge(M, on='number_mp', how='left')
V = vz('lit/J_A_A_654_A56.tsv'); V['number_mp'] = pd.to_numeric(V.Num, errors='coerce')
for c in ['D', 'e_D', 'c/a', 'e_c/a']: V[c] = pd.to_numeric(V[c], errors='coerce')
F = F.merge(V[['number_mp', 'D', 'e_D', 'c/a', 'e_c/a']].rename(columns={'D': 'D_SPHERE', 'e_D': 'e_D_SPHERE', 'c/a': 'ca_SPHERE', 'e_c/a': 'e_ca_SPHERE'}), on='number_mp', how='left')
B = pd.read_csv('dr4_binary_cands.csv'); F['dr4_astrometric_binary_cand'] = F.number_mp.isin(B.number_mp)
T = pd.read_csv('transits_with_radius.csv')
F['snr_med'] = F.number_mp.map((T.rho / T.rho_err).groupby(T.number_mp).median())
# empirical calibration of the D_eq uncertainty against SPHERE: add a fractional term in quadrature so chi2/N = 1
V = F.dropna(subset=['D_SPHERE'])
for s_sys in np.arange(0, 0.2, 0.0005):
    z = (V.D_eq - V.D_SPHERE) / np.sqrt(V.e_Deq ** 2 + (s_sys * V.D_eq) ** 2 + V.e_D_SPHERE ** 2)
    if np.mean(z ** 2) <= 1: break
e1 = np.sqrt(F.e_Deq ** 2 + (s_sys * F.D_eq) ** 2)
# reliability flags: resolved, adequate S/N, and a well-determined ellipsoid scale (no axis ratio at its bound)
F['size_ok'] = (F.rho_med >= 0.25) & (F.snr_med >= 3) & (e1 / F.D_eq <= 0.2) & ~F.at_bound.astype(bool)
F['shape_ok'] = F.significant & (F.rho_med >= 0.35) & F.size_ok
# extra error term below 0.5 px, from the scatter about NEOWISE: the NEOWISE contribution is taken from rho >= 0.5,
# where the Gaia error is validated by SPHERE, and the remainder in each bin is attributed to Gaia
def rsd(x): return 1.4826 * np.median(np.abs(x - np.median(x)))
Tm = F[F.size_ok & F.D_w.notna()]; lr = np.log(Tm.D_eq / Tm.D_w); ef = (e1 / F.D_eq)[Tm.index]
ref = Tm.rho_med >= 0.5; sN2 = rsd(lr[ref]) ** 2 - np.median(ef[ref]) ** 2
F['s_rho'] = 0.0
for lo, hi in ((0.25, 0.35), (0.35, 0.5)):
    k = (Tm.rho_med >= lo) & (Tm.rho_med < hi)
    sb = np.sqrt(max(rsd(lr[k]) ** 2 - sN2 - np.median(ef[k]) ** 2, 0))
    F.loc[(F.rho_med >= lo) & (F.rho_med < hi), 's_rho'] = sb
    print('extra error term for rho %.2f-%.2f: %.3f (N=%d)' % (lo, hi, sb, k.sum()))
F.loc[F.rho_med < 0.25, 's_rho'] = F.loc[(F.rho_med >= 0.25) & (F.rho_med < 0.35), 's_rho'].max()
F['e_Deq_cal'] = np.sqrt(e1 ** 2 + (F.s_rho * F.D_eq) ** 2)
print('size_ok', F.size_ok.sum(), 'shape_ok', F.shape_ok.sum())
print('D_eq systematic term from SPHERE: %.3f' % s_sys)
# known albedo-dependent offset against thermal diameters below 0.4 px (paper Sect. 5.2): warn for bright objects
F['albedo_warn'] = F.size_ok & (F.rho_med < 0.4) & ((F.pV >= 0.15) | (F.pV_a >= 0.15))
# period / sense scan for the shape sample (sensescan.py); NaN elsewhere
F['dchi2_opp_scan'] = np.nan
if os.path.exists('sensescan.csv'):
    SS = pd.read_csv('sensescan.csv').set_index('number_mp')
    m = F.number_mp.isin(SS.index) & F.shape_ok
    F.loc[m, 'dchi2_opp_scan'] = F.loc[m, 'number_mp'].map(SS.dchi2_opp_scan).values
F.to_csv('catalog3.csv', index=False)
print(len(F), 'objects;', F.P_source.value_counts().to_dict(), 'significant', F.significant.sum())
