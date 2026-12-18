"""Write paper/main.tex from paper/main_template.tex, replacing every @@name@@ with a number computed here from
catalog3.csv, the sphere simulations (null3_*.csv), the injections (inj3_1.csv), sensescan.csv, bias_bins.csv and
transits_with_radius.csv, stats4.json and fig_fits_ranges.csv. Numbers that describe the data are not typed into the template. All values are also
written to paper/numbers.txt."""
import numpy as np, pandas as pd, glob, re, json
from scipy.stats import spearmanr

C = pd.read_csv('catalog3.csv'); g = C[C.shape_ok]; S = C[C.D_SPHERE.notna()]; r = S.D_eq / S.D_SPHERE
rms = lambda x: 100 * np.sqrt(((x - 1) ** 2).mean())
WORDS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
def nw(n, cap=False):
    w = WORDS[n] if 0 <= n < len(WORDS) else '{:,}'.format(n).replace(',', '{,}')
    return w[0].upper() + w[1:] if cap else w
def nl_(n): return '{:,}'.format(int(n)).replace(',', '{,}')
def names(df): return [x.replace('_', ' ').title() for x in df.name]
def andlist(xs): return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
def num(df, k): return df[df.name == k].iloc[0]
V = {}

# ---- periods (Sect. 2.3)
b = C[C.P_DR4.notna() & C.P_LCDB.notna()]
V['per_both'] = nl_(len(b)); V['per_01'] = str((abs(b.P_DR4 / b.P_LCDB - 1) > 0.001).sum()); V['per_q'] = str((b.drift_rot > 0.25).sum())

# ---- Fig. 2 (bias against thermal diameters)
BB = pd.read_csv('bias_bins.csv'); ba_ = BB[BB['sample'] == 'R_all']
mid = ba_[(ba_.lo >= 0.25) & (ba_.hi <= 1.0)]; last = ba_[ba_.lo >= 1.0].iloc[0]; low = ba_[ba_.hi <= 0.2]
V['bias_mid'] = '%.2f and %.2f' % (mid['median'].min(), mid['median'].max()); V['bias_last'] = '%.2f' % last['median']; V['n_bias_last'] = str(int(last.n))
V['bias_low'] = '%.0f--%.0f' % (100 * (low['median'].min() - 1), 100 * (low['median'].max() - 1))

# ---- significance (Sect. 4.3)
N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null3_*.csv'))]); N = N[N.number_mp.isin(C.number_mp)]
nreal = N.groupby('number_mp').size()
V['nreal_min'] = nw(int(nreal.min())); V['nreal_max'] = str(int(nreal.max()))
V['n_more'] = str((nreal > nreal.min()).sum())
M = C.groupby(['rbin', 'nbin']).n_null_bin.first(); V['M_min'] = nl_(M.min()); V['M_max'] = nl_(M.max())
fp = lambda D: sum(len(grp) * np.floor(0.002 * (grp.n_null_bin.iloc[0] + 1)) / (grp.n_null_bin.iloc[0] + 1) for _, grp in D.groupby(['rbin', 'nbin']))
V['nfp'] = '%.1f' % fp(C); V['nfp35'] = '%.1f' % fp(C[C.rho_med >= 0.35]); V['n35'] = str((C.rho_med >= 0.35).sum())
nb = N.groupby(pd.cut(N.rho_med, [0, 0.25, 0.35, 0.5, 10]), observed=True).ba.median().values
V['nullba0'] = '%.2f' % nb[0]; V['nullba'] = '%.2f, %.2f and %.2f' % tuple(nb[1:])
V['nsig'] = str(C.significant.sum()); V['nnsig'] = nl_((~C.significant).sum())
V['nshape'] = str(len(g)); V['nsize'] = str(C.size_ok.sum())
V['dmin'] = '%.0f' % C[C.size_ok].D_eq.min(); V['dmax'] = '%.0f' % C[C.size_ok].D_eq.max(); V['dmed'] = '%.0f' % C[C.size_ok].D_eq.median()

# permutation null (permnull.py) against the Gaussian sphere simulations, objects with rho >= 0.35 px
PN = pd.read_csv('permnull.csv'); PN = PN.join(C.set_index('number_mp')[['rbin', 'nbin', 'thr_002']], on='number_mp')
NN = N.copy(); NN['rbin'] = pd.cut(NN.rho_med, [0, 0.25, 0.35, 0.5, 10], labels=False); NN['nbin'] = pd.cut(NN.n, [0, 35, 10000], labels=False, right=False)
cmp_ = []
for rb in (2, 3):
    pq = PN[PN.rbin == rb].dchi2; nq = NN[(NN.rbin == rb) & NN.number_mp.isin(PN.number_mp)].dchi2
    cmp_.append((pq.median(), nq.median(), pq.quantile(0.99), nq.quantile(0.99)))
V['perm_n'] = str(len(PN))
V['perm_med'] = '%.1f and %.1f' % (cmp_[0][0], cmp_[1][0]); V['null_med'] = '%.1f and %.1f' % (cmp_[0][1], cmp_[1][1])
V['perm_p99'] = '%.0f and %.0f' % (cmp_[0][2], cmp_[1][2]); V['null_p99'] = '%.0f and %.0f' % (cmp_[0][3], cmp_[1][3])
V['perm_exc'] = nw(int((PN.dchi2 > PN.thr_002).sum())); V['perm_exp'] = '%.1f' % (0.002 * len(PN))

# ---- injections (Sect. 4.4); the table itself is written by make_tables.py
I = pd.read_csv('inj3_1.csv'); I = I[I.number_mp.isin(C.number_mp)].copy()
I['sig'] = I.dchi2 > I.number_mp.map(C.set_index('number_mp').thr_002)
dd = [100 * I.sig[(I.rho_med >= lo) & (I.rho_med < hi) & (I.ba_true < 0.7)].mean() for lo, hi in ((0.35, 0.5), (0.5, 10))]
V['inj_det35'] = '%.0f--%.0f' % (min(dd), max(dd))
bb_ = [I[I.sig & (I.rho_med >= lo) & (I.rho_med < hi)] for lo, hi in ((0.25, 0.35), (0, 0.25))]
V['inj_ba_bias'] = '%.2f--%.2f' % tuple(-(x.ba - x.ba_true).median() for x in bb_); V['inj_d_bias'] = '%.0f--%.0f' % tuple(-100 * (x.D_eq / x.Deq_true - 1).median() for x in bb_)
k = (I.rho_med >= 0.5) & (I.ba_true >= 0.7); p_ = I.sig[k].mean(); V['inj_det05e'] = '%.2f' % np.sqrt(p_ * (1 - p_) / k.sum())

# ---- SPHERE diameters (Sect. 5.1)
V['sph_med'] = '%.3f' % r.median(); V['sph_rms'] = '%.1f' % rms(r)
V['sph_mad'] = '%.1f' % (100 * 1.4826 * np.median(abs(r - r.median())))
V['sph_rms_sig'] = '%.1f' % rms(r[S.significant]); V['n_sph_sig'] = str(S.significant.sum()); V['sph_rms_nsig'] = '%.1f' % rms(r[~S.significant])
s = S[S.D_w.notna()]; V['n_sph_w'] = str(len(s)); V['sph_rms_w'] = '%.1f' % rms(s.D_eq / s.D_SPHERE); V['w_rms_sph'] = '%.1f' % rms(s.D_w / s.D_SPHERE)
s = S[S.D_a.notna()]; V['n_sph_a'] = str(len(s)); V['sph_rms_a'] = '%.1f' % rms(s.D_eq / s.D_SPHERE); V['a_rms_sph'] = '%.1f' % rms(s.D_a / s.D_SPHERE)
V['sph_rms_nokl'] = '%.1f' % rms(r[S.name != 'kleopatra'])
V['kle'] = '%.0f' % (100 * (num(S, 'kleopatra').D_eq / num(S, 'kleopatra').D_SPHERE - 1))
V['kal'] = '%.0f' % (100 * (num(S, 'kalliope').D_eq / num(S, 'kalliope').D_SPHERE - 1))
for ss in np.arange(0, 0.2, 0.0005):
    z = (S.D_eq - S.D_SPHERE) / np.sqrt(S.e_Deq ** 2 + (ss * S.D_eq) ** 2 + S.e_D_SPHERE ** 2)
    if np.mean(z ** 2) <= 1: break
V['s_sys'] = '%.1f' % (100 * ss)
z = (S.D_eq - S.D_SPHERE) / np.sqrt(S.e_Deq ** 2 + S.e_D_SPHERE ** 2); V['chi2_formal'] = '%.0f' % np.mean(z ** 2)
sr = C.groupby(pd.cut(C.rho_med, [0.25, 0.35, 0.5]), observed=True).s_rho.first().values
V['srho1'] = '%.0f' % (100 * sr[0]); V['srho2'] = '%.0f' % (100 * sr[1])
ee = [100 * (C.e_Deq_cal / C.D_eq)[C.size_ok & (C.rho_med >= lo) & (C.rho_med < hi)].median() for lo, hi in ((0.25, 0.35), (0.35, 0.5), (0.5, 10))]
V['e_lo'] = '%.0f' % ee[0]; V['e_mid'] = '%.1f' % ee[1]; V['e_hi'] = '%.1f' % ee[2]
e1 = np.sqrt(C.e_Deq ** 2 + (ss * C.D_eq) ** 2)
V['n_degen'] = str(((C.rho_med >= 0.25) & (C.snr_med >= 3) & ((e1 / C.D_eq > 0.2) | C.at_bound.astype(bool))).sum())
V['n_dens'] = str((C.size_ok & (C.e_Deq_cal / C.D_eq <= 0.05) & C.D_SPHERE.isna()).sum())
V['n_dens_all'] = str((C.size_ok & (C.e_Deq_cal / C.D_eq <= 0.05)).sum())
for k_, nm_ in (('ceres', 'cer'), ('vesta', 'ves')):
    q = num(C, k_); V[nm_ + '_ax'] = '%.0f\\times%.0f\\times%.0f' % (2 * q.a, 2 * q.b, 2 * q.c)

# ---- thermal (Sect. 5.2): ratio of the sphere diameter to the thermal diameter in bins of the apparent radius
# predicted from the thermal diameter, so that no ellipsoid-quality cut and no binning on the measured size enter
T = pd.read_csv('transits_with_radius.csv', usecols=['number_mp', 'g', 'rho', 'rho_err', 'bp', 'rp'])
T['snr'] = T.rho / T.rho_err; T['col'] = T.bp - T.rp
A = C.join(T.groupby('number_mp').agg(G=('g', 'median'), snr=('snr', 'median'), col=('col', 'median')), on='number_mp')
RBT = [0.2, 0.25, 0.3, 0.4, 10]; RBL = ['0.20--0.25', '0.25--0.30', '0.30--0.40', '$\\ge0.40$']; AB = [0, 0.06, 0.15, 1]
rows = []
for Dc, pv, lab in (('D_w', 'pV', 'NEOWISE'), ('D_a', 'pV_a', 'AKARI')):
    t = A[A[Dc].notna()].copy(); t['rp'] = t.rho_med * t[Dc] / t.D_sph; t['q'] = t.D_sph / t[Dc]
    V['n_th_' + lab] = str(((t.rp >= 0.2)).sum())
    for i, rl in enumerate(RBL):
        u = t[(t.rp >= RBT[i]) & (t.rp < RBT[i + 1])]
        cells = []
        for j in range(3):
            v = u[(u[pv] >= AB[j]) & (u[pv] < AB[j + 1])]
            cells.append('%.2f (%d)' % (v.q.median(), len(v)) if len(v) >= 5 else '--')
        rows.append('%s & %s & %s \\\\' % (lab if i == 0 else '', rl, ' & '.join(cells)))
V['thermal_rows'] = '\n'.join(rows)
# ranges quoted in the abstract and Sect. 5.2, from the same bins as the table (both catalogs)
dk, br_lo, br_hi = [], [], []
for Dc, pv in (('D_w', 'pV'), ('D_a', 'pV_a')):
    t = A[A[Dc].notna()].copy(); t['rp'] = t.rho_med * t[Dc] / t.D_sph; t['q'] = t.D_sph / t[Dc]
    for i in range(4):
        u = t[(t.rp >= RBT[i]) & (t.rp < RBT[i + 1])]
        v = u[u[pv] < 0.06]; dk.append(v.q.median())
        v = u[u[pv] >= 0.15]; (br_lo if RBT[i] < 0.3 else br_hi if RBT[i] >= 0.4 else []).append(v.q.median())
V['th_dark_rng'] = '%.0f--%.0f' % (100 * (1 - max(dk)), 100 * (1 - min(dk)))
V['th_brlo_rng'] = '%.0f--%.0f' % (100 * (min(br_lo) - 1), 100 * (max(br_lo) - 1))
V['th_brhi_rng'] = '%.0f--%.0f' % (100 * (min(br_hi) - 1), 100 * (max(br_hi) - 1))
t = A[A.D_w.notna()].copy(); t['rp'] = t.rho_med * t.D_w / t.D_sph; t['q'] = t.D_sph / t.D_w
for lo, hi, key in ((0.2, 0.3, 'a'), (0.3, 0.4, 'b')):
    u = t[(t.rp >= lo) & (t.rp < hi)]
    for a0, a1, kk in ((0, 0.06, 'd'), (0.15, 1, 'b')):
        v = u[(u.pV >= a0) & (u.pV < a1)]
        V['th_%s%s_n' % (key, kk)] = str(len(v)); V['th_%s%s_snr' % (key, kk)] = '%.0f' % v.snr.median()
        V['th_%s%s_r' % (key, kk)] = '%.2f' % v.q.median(); V['th_%s%s_G' % (key, kk)] = '%.1f' % v.G.median(); V['th_%s%s_col' % (key, kk)] = '%.2f' % v.col.median()
# regression at rho_pred >= 0.4: ln(D/D_NEOWISE) on log10 pV, G and BP-RP
u = t[(t.rp >= 0.4) & t.col.notna() & (t.pV > 0)]
X = np.c_[np.ones(len(u)), np.log10(u.pV), u.G - u.G.median(), u.col - u.col.median()]; y = np.log(u.q)
bb, *_ = np.linalg.lstsq(X, y, rcond=None); cov = ((y - X @ bb) ** 2).sum() / (len(y) - 4) * np.linalg.inv(X.T @ X); eb = np.sqrt(np.diag(cov))
V['reg_n'] = str(len(u)); V['reg_pv'] = '%.2f\\pm%.2f' % (bb[1], eb[1]); V['reg_col'] = '%.2f\\pm%.2f' % (bb[3], eb[3]); V['reg_G'] = '%.3f\\pm%.3f' % (bb[2], eb[2])
def ols(X, y):
    bb, *_ = np.linalg.lstsq(X, y, rcond=None); cov = ((y - X @ bb) ** 2).sum() / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X); return bb, np.sqrt(np.diag(cov))
b1, e1_ = ols(np.c_[np.ones(len(u)), np.log10(u.pV)], y)
# the same regression with the independent AKARI albedo (the NEOWISE albedo is derived from the NEOWISE diameter)
ua = t[(t.rp >= 0.4) & t.col.notna() & (t.pV_a > 0)]
ba2, ea2 = ols(np.c_[np.ones(len(ua)), np.log10(ua.pV_a), ua.G - ua.G.median(), ua.col - ua.col.median()], np.log(ua.q))
V['reg_a_n'] = str(len(ua)); V['reg_a_pv'] = '%.2f\\pm%.2f' % (ba2[1], ea2[1]); V['reg_a_col'] = '%.2f\\pm%.2f' % (ba2[3], ea2[3])
# below 0.4 pixel: albedo and apparent magnitude are collinear; with the diameter and the albedo from different catalogs
for Dc, pv, kk in (('D_w', 'pV', 'ww'), ('D_w', 'pV_a', 'wa'), ('D_a', 'pV', 'aw')):
    tl = A[A[Dc].notna()].copy(); tl['rp'] = tl.rho_med * tl[Dc] / tl.D_sph; tl['q'] = tl.D_sph / tl[Dc]
    ul = tl[(tl.rp >= 0.2) & (tl.rp < 0.4) & (tl[pv] > 0)]
    bl, el = ols(np.c_[np.ones(len(ul)), np.log10(ul[pv]), ul.G - ul.G.median()], np.log(ul.q))
    V['lo_%s_n' % kk] = str(len(ul)); V['lo_%s_pv' % kk] = '%.2f\\pm%.2f' % (bl[1], el[1]); V['lo_%s_G' % kk] = '%.3f\\pm%.3f' % (bl[2], el[2])
    if kk == 'wa': V['lo_wa_r'] = '%.2f' % np.corrcoef(np.log10(ul[pv]), ul.G)[0, 1]
# NEOWISE ratio binned by the independent AKARI albedo
u = t[t.pV_a.notna()]
cr = [u[(u.rp >= lo) & (u.rp < hi) & (u.pV_a >= a0) & (u.pV_a < a1)].q.median() for lo, hi in ((0.2, 0.4), (0.4, 10)) for a0, a1 in zip(AB[:-1], AB[1:])]
V['xalb_lo'] = '%.2f, %.2f and %.2f' % tuple(cr[:3]); V['xalb_hi'] = '%.2f, %.2f and %.2f' % tuple(cr[3:])
TT = C[C.size_ok]
for col, key in (('D_w', 'w'), ('D_a', 'a')):
    tt = TT[TT[col].notna()]; V['th_' + key] = '%.2f' % (tt.D_eq / tt[col]).median(); V['n_th_' + key] = str(len(tt))
V['n_albwarn'] = str(C.albedo_warn.sum())
pa = S.pV.fillna(S.pV_a); sb = [S[(pa >= a0) & (pa < a1)] for a0, a1 in zip(AB[:-1], AB[1:])]
V['sph_alb'] = '%.2f, %.2f and %.2f' % tuple((x.D_eq / x.D_SPHERE).median() for x in sb); V['sph_alb_n'] = '%d, %d and %d' % tuple(len(x) for x in sb)
dk = sb[0][sb[0].D_w.notna()]; V['n_sph_dark_w'] = nw(len(dk)); V['sph_dark_w'] = '%.0f' % (100 * ((dk.D_w / dk.D_SPHERE).median() - 1))

# ---- axis ratios (Sect. 5.3)
m = S.ca_SPHERE.notna(); V['ca_r'] = '%.2f' % np.corrcoef(S.ca[m], S.ca_SPHERE[m])[0, 1]
V['ca_off'] = '%.2f' % (S.ca[m] - S.ca_SPHERE[m]).median(); V['ca_rms'] = '%.2f' % np.sqrt(((S.ca[m] - S.ca_SPHERE[m]) ** 2).mean())
kl = num(S, 'kleopatra'); V['kle_ca'] = '%.2f' % kl.ca; V['kle_ca_s'] = '%.2f' % kl.ca_SPHERE
m = g.ba_DR4.notna(); gg = g[m]; V['n_badr4'] = str(m.sum()); V['ba_off'] = '%.2f' % (gg.ba - gg.ba_DR4).median()
V['ba_r'] = '%.2f' % np.corrcoef(gg.ba, gg.ba_DR4)[0, 1]; V['ba_rs'] = '%.2f' % spearmanr(gg.ba, gg.ba_DR4)[0]
out3 = gg.assign(d=(gg.ba - gg.ba_DR4).abs()).nlargest(3, 'd').sort_values('number_mp')
V['ba_out'] = andlist(['(%d) %s' % (a, b_) for a, b_ in zip(out3.number_mp, names(out3))])
h = gg.drop(out3.index); V['ba_r3'] = '%.2f' % np.corrcoef(h.ba, h.ba_DR4)[0, 1]
cbb = g[g.cb >= 0.999]; V['n_cbb'] = nw(len(cbb))
V['elam'] = '%.0f' % (g.e_lam * np.cos(np.radians(g.bet))).median(); V['ebet'] = '%.0f' % g.e_bet.median()

# ---- spin axes (Sect. 5.4)
G_ = C[C.significant]
k = G_.rho_med >= 0.5; V['n_p05'] = str(G_[k].sep_LCDB.notna().sum()); V['p05'] = '%.0f' % G_[k].sep_LCDB.median(); V['f05'] = '%.0f' % (100 * (G_[k].sep_LCDB.dropna() < 20).mean())
k = (G_.rho_med >= 0.35) & (G_.rho_med < 0.5); V['n_p035'] = str(G_[k].sep_LCDB.notna().sum()); V['p035'] = '%.0f' % G_[k].sep_LCDB.median()
k = G_.rho_med < 0.35; V['n_plt'] = str(G_[k].sep_LCDB.notna().sum()); V['plt'] = '%.0f' % G_[k].sep_LCDB.median()
V['pole_med'] = '%.1f' % g.sep_LCDB.median(); V['pole_med_r'] = '%.0f' % g.sep_LCDB.median(); V['n_pl'] = str(g.sep_LCDB.notna().sum())
V['f20_shape'] = '%.0f' % (100 * (g.sep_LCDB.dropna() < 20).mean())
V['pole_ao'] = '%.1f' % g[g.class_LCDB_pole == 0].sep_LCDB.median(); V['n_ao'] = str((g.sep_LCDB.notna() & (g.class_LCDB_pole == 0)).sum())
V['pole_oth'] = '%.1f' % g[g.class_LCDB_pole > 0].sep_LCDB.median(); V['n_oth'] = str((g.sep_LCDB.notna() & (g.class_LCDB_pole > 0)).sum())
V['n_gaiapole'] = nw(int((g.sep_LCDB.notna() & (g.class_LCDB_pole == 2)).sum()))
V['pole_d23'] = '%.1f' % g.sep_D23.median(); V['n_d23'] = str(g.sep_D23.notna().sum()); V['pole_dr4'] = '%.1f' % g.sep_DR4.median(); V['n_dr4'] = str(g.sep_DR4.notna().sum())
hy = num(g, 'hygiea'); V['hyg_sep'] = '%.0f' % hy.sep_LCDB; V['hyg_ba'] = '%.2f' % hy.ba
out = g[g.sep_LCDB > 30]; V['n_out30'] = nw(len(out), cap=True)
wp = g[g.sep_LCDB.notna() & (g.P_source == 'LCDB')]
V['n_wp'] = str(len(wp)); V['n_sameref'] = str((wp.ref_LCDB == wp.ref_LCDB_pole).sum())
gp = wp[wp.ref_LCDB.str.startswith(('Martikainen', 'Cellino', 'Durech 2018d', 'Durech 2019', 'Durech 2023'))]; V['n_gaiaP'] = nw(len(gp)); V['n_gaiaP_ao'] = nw(int((gp.class_LCDB_pole == 0).sum()))
# sense of rotation (period scan)
D = pd.read_csv('sensescan.csv'); D = D[D.number_mp.isin(g.number_mp)]
V['scan_n'] = str(len(D)); V['scan_flip'] = str(D.best_is_opp.sum())
fl = D[D.best_is_opp]
V['scan_same5'] = str((D.pole_shift_same > 5).sum()); V['scan_same_max'] = '%.0f' % D.pole_shift_same.max()
V['scan_best5'] = str((D.pole_shift_best > 5).sum()); V['scan_best20'] = nw(int((D.pole_shift_best > 20).sum()))
V['scan_P0'] = str((D.x_same.abs() < 1e-9).sum())
V['gain_95'] = '%.0f' % D.gain_same.quantile(0.95); V['gain_max'] = '%.0f' % D.gain_same.max()
gm = D.loc[D.gain_same.idxmax()]; V['gain_max_name'] = '(%d) %s' % (gm.number_mp, gm['name'].title())
THR = float(np.ceil(D.gain_same.max() / 5) * 5); V['sense_thr'] = '%.0f' % THR
V['n_sense_ok'] = str((D.dchi2_opp_scan >= THR).sum()); V['n_sense_ok_fixed'] = str((D.dchi2_opp_fixed >= THR).sum())
V['scan_edge'] = nw(int((D.x_opp.abs() > 3.95).sum()))
ce = D[D.name == 'ceres'].iloc[0]; ve = D[D.name == 'vesta'].iloc[0]
V['ce_scan'] = '%.0f' % ce.dchi2_opp_scan; V['ve_fix'] = '%.0f' % ve.dchi2_opp_fixed; V['ve_scan'] = '%.0f' % ve.dchi2_opp_scan
pl = D[D.name == 'pallas'].iloc[0]; V['pa_fix'] = '%.0f' % pl.dchi2_opp_fixed; V['pa_scan'] = '%.0f' % pl.dchi2_opp_scan

# ---- elongated and binary bodies (Sect. 6.2)
an = num(g, 'antiope'); V['ant_ba'] = '%.2f\\pm%.2f' % (an.ba, an.e_ba); V['ant_sep'] = '%.0f' % an.sep_LCDB; V['ant_2a'] = '%.0f' % (2 * an.a)
V['kle_ba'] = '%.2f' % kl.ba; V['hek_ba'] = '%.2f' % num(g, 'hektor').ba
sy = num(g, 'sylvia'); eu = num(g, 'eugenia')
V['sy_ba'] = '%.2f' % sy.ba; V['eu_ba'] = '%.2f' % eu.ba; V['sy_ca'] = '%.2f' % sy.ca; V['eu_ca'] = '%.2f' % eu.ca
V['nbin'] = nw(int(g.dr4_astrometric_binary_cand.sum()), cap=True)
# objects without a pole in the LCDB or D23
nlp = g[g.sep_LCDB.isna() & g.sep_D23.isna()].sort_values('number_mp')
V['nnopole'] = nw(len(nlp)); V['nopole_list'] = andlist(['(%d) %s' % (a, b_) for a, b_ in zip(nlp.number_mp, names(nlp))])
V['nopole_fap'] = '%.4f--%.4f' % (nlp.fap.min(), nlp.fap.max()); V['nopole_dchi2'] = '%.0f--%.0f' % (nlp.dchi2.min(), nlp.dchi2.max())
V['nopole_ndr4p'] = 'All' if (nlp.P_source == 'DR4').all() else nw(int((nlp.P_source == 'DR4').sum()), cap=True)
fa = nlp[nlp.sep_DR4 >= 20]; V['nopole_far'] = andlist(names(fa)) if len(fa) else 'none'
V['nopole_seps'] = andlist(['$%.0f^\\circ$ for %s' % (x, n_) for x, n_ in zip(nlp.sep_DR4, names(nlp))])
nwk = int((nlp.dchi2_opp_scan < THR).sum())
V['nopole_weak_text'] = ('The sense of rotation is undetermined for all of them.' if nwk == len(nlp) else
                         'The sense of rotation is undetermined for %s of them.' % nw(nwk) if nwk else 'The sense of rotation is determined for all of them.')

# ---- DR4 comparison (Sect. 6.3)
bad = g[g.sep_DR4 > 40]; lit = bad.sep_LCDB.fillna(bad.sep_D23)
V['n_dr4bad'] = nw(len(bad), cap=True); V['n_dr4bad_lit_c'] = nw(int(lit.notna().sum()), cap=True); V['n_dr4bad_ok'] = nw(int((lit < 20).sum()))
dah = g[g.name.isin(['daphne', 'ausonia', 'hektor'])]
V['dah_dr4'] = ', '.join('%.0f' % x for x in dah.sep_DR4[:-1]) + ' and %.0f' % dah.sep_DR4.iloc[-1]
V['dah_range'] = '%.0f--%.0f' % (dah.sep_LCDB.min(), dah.sep_LCDB.max())
V['dah_mir'] = '%.0f--%.0f' % (dah.sep_DR4_mirror.min(), dah.sep_DR4_mirror.max()); V['dah_dmir'] = '%.0f--%.0f' % (dah.dchi2_mirror.min(), dah.dchi2_mirror.max())
agree = g[(g.sep_LCDB < 20) & g.dchi2_mirror.notna()]; V['dmir_agree'] = '%.0f' % agree.dchi2_mirror.median()
V['dmir_agree_lo'] = '%.0f' % agree.dchi2_mirror.quantile(0.1)
dp = g[g.P_source == 'DR4']; V['n_dr4p'] = nw(len(dp)); V['dr4p_seps'] = andlist(['%.0f' % x for x in sorted(dp.sep_DR4)]) + '$^\\circ$'

# ---- checks of Sect. 3.3, robustness of the significance count, sense against references, floor, binaries (stats4.py)
J = json.load(open('stats4.json'))
V['smear_nsig'] = nw(J['smear_nsig']); V['smear_dba'] = '%.3f' % J['smear_dba_med']; V['smear_dca'] = '%.3f' % J['smear_dca_med']; V['smear_dmax'] = '%.3f' % J['smear_dax_max']
assert J['smear_nstay'] == J['smear_nsig'] and J['smear_ngain'] == 0, 'smear-refit sentence assumes no change of significance'
FL = J['dr4f_flagged']; V['dr4f_nflag'] = nw(J['dr4f_n'] - J['dr4f_n0']); V['dr4f_n0'] = str(J['dr4f_n0']); V['dr4f_med0'] = '%.0f' % J['dr4f_med0']
named = [nm for nm in ('melpomene', 'thia', 'ausonia', 'daphne', 'hektor', 'antiope', 'alauda', 'liguria', 'lumen') if nm in FL]
V['dr4f_named'] = andlist([nm.title() for nm in named])
fo = [nm for nm in names(out3) if nm.lower() in FL]
V['ba_out_flag'] = '' if not fo else ('DPAC flags the DR4 solution%s of %s as less reliable (Section~\\ref{sec:dr4}).' % ('s' if len(fo) > 1 else '', andlist(fo)))
fd = [nm for nm in names(dah) if nm.lower() in FL]
V['dah_flag_text'] = '' if not fd else ' (DPAC itself flags the solution%s of %s)' % ('s' if len(fd) > 1 else '', andlist(fd))
# bins in which the significance threshold is the single largest null value
bb_ = C.groupby(['rbin', 'nbin']).n_null_bin.first(); kk_ = np.floor(0.002 * (bb_ + 1)).astype(int)
V['nbin_k1'] = nw(int((kk_ == 1).sum())); V['nbin_all'] = nw(len(bb_))
V['smear_q'] = '%.3f--%.3f' % (J['smear_q_lo'], J['smear_q_hi']); V['smear_slope'] = '%.1f\\pm%.1f' % (J['smear_slope'], J['smear_slope_e'])
V['phase_bins'] = '%.3f, %.3f, %.3f and %.3f' % tuple(J['phase_bins']); V['phase_slope'] = '%.2f\\pm%.2f' % (J['phase_slope'], J['phase_slope_e'])
V['mag_slope'] = '%.1f\\pm%.1f' % (J['mag_slope'], J['mag_slope_e']); V['G_lo'] = '%.1f' % J['G_min']; V['G_hi'] = '%.1f' % J['G_max']
V['scan_sun_min'] = '%.0f' % J['scan_sun_min']; V['scansun_slope'] = '%.2f\\pm%.2f' % (J['scansun_slope'], J['scansun_slope_e'])
V['sys_nobj'] = str(J['sys_nobj'])
V['nsig_parent'] = str(J['nsig_parent']); V['nsig_boot'] = '%.0f--%.0f' % (J['nsig_boot_lo'], J['nsig_boot_hi'])
for k_ in ('sense_n', 'sense_agree', 'sense_det_n', 'sense_det_agree', 'sense_und_n', 'sense_und_agree', 'sense_neg_n', 'sense_neg_agree'): V[k_] = str(J[k_])
V['sense_n_ambig'] = nw(J['sense_n_ambig']); V['sense_ambig_list'] = andlist(J['sense_ambig_list'])
dx = J['sense_det_disagree']
V['sense_det_exc'] = '' if not dx else (' The exception among the determined cases is %s.' % dx[0] if len(dx) == 1 else ' The exceptions among the determined cases are %s.' % andlist(dx))
V['floor0_n'] = str(J['floor0_n']); V['floor0_lt025'] = str(J['floor0_lt025']); V['floor0_redchi2'] = '%.2f' % J['floor0_redchi2']
V['bin_dmin'] = '%.1f' % J['bin_dmin_mas']; V['bin_ba_lo'] = '%.2f' % J['bin_ba_lo']; V['bin_ba_hi'] = '%.2f' % J['bin_ba_hi']
V['big_n'] = nw(J['big_n']); V['big_med'] = '%.3f' % J['big_med']; V['big_rng'] = '%.3f--%.3f' % (J['big_lo'], J['big_hi'])
bl = J['big_list']; V['big_iris'] = '%.0f' % (100 * (bl['iris'] - 1)); V['big_pallas'] = '%.0f' % (100 * (bl['pallas'] - 1))
RF = pd.read_csv('fig_fits_ranges.csv').set_index('name')
V['fit_kle_f'] = '%.1f' % RF.loc['kleopatra', 'ratio_max_min']; V['fit_hek_f'] = '%.1f' % RF.loc['hektor', 'ratio_max_min']
V['fit_pal_rng'] = '%.0f' % (100 * (RF.loc['pallas', 'ratio_max_min'] - 1)); V['fit_pal_rms'] = '%.1f' % (100 * RF.loc['pallas', 'rms_rel'])
nd = C[(C.rho_med >= 0.25) & (C.snr_med >= 3) & ((e1 / C.D_eq > 0.2) | C.at_bound.astype(bool))]
V['n_degen_bound'] = str(int(nd.at_bound.sum()))

tpl = open('paper/main_template.tex').read(); tex = tpl
V = {k_: re.sub(r'(?<![\d.])-0\.0+(?![\d])', lambda m: m.group(0)[1:], v) for k_, v in V.items()}  # no negative zero
for k_, v in V.items(): tex = tex.replace('@@%s@@' % k_, v)
left = sorted(set(re.findall(r'@@(\w+)@@', tex)))
for k_ in [k_ for k_ in V if k_.startswith(('n_th_', 'th_bb_', 'th_bd_'))]:  # side products of the thermal loops, not quoted
    if '@@%s@@' % k_ not in tpl: del V[k_]
unused = sorted(k_ for k_ in V if '@@%s@@' % k_ not in tpl)
open('paper/main.tex', 'w').write(tex)
open('paper/numbers.txt', 'w').write('\n'.join('%s = %s' % (k_, V[k_].replace('\n', ' | ')) for k_ in sorted(V)) + '\n')
print('filled', len(V) - len(unused), 'placeholders; left in text:', left, '; computed but unused:', unused)
