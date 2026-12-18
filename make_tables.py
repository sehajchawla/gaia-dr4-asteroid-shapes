"""Write LaTeX table bodies used by the paper."""
import numpy as np, pandas as pd
F = pd.read_csv('catalog3.csv')
nm = lambda r: '(%d) %s' % (r.number_mp, r['name'].replace('_', ' ').title())
def vec(l, b): l, b = np.radians(l), np.radians(b); return np.array([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
def axsep(l1, b1, l2, b2): return np.degrees(np.arccos(np.clip(abs(vec(l1, b1) @ vec(l2, b2)), 0, 1)))
f0 = lambda v, fmt='%.0f': '--' if not np.isfinite(v) else (fmt % v).replace('-0', '0') if fmt % v == '-0' else fmt % v
# shape sample (Table 4)
S = F[F.shape_ok].sort_values('number_mp')
L = []
for _, r in S.iterrows():
    sep = r.sep_LCDB if not np.isnan(r.sep_LCDB) else r.sep_D23
    e1 = lambda v: max(v, 0.01) if np.isfinite(v) else np.nan
    cbb = r.cb >= 0.999  # c/b at its upper bound: b = c
    L.append('%s%s & %.4f%s & %d & %.2f & %.0f$\\pm$%.0f & %.2f$\\pm$%.2f & %.2f%s & %.0f & %+.0f & %.0f & %s & %s & %s%s \\\\' % (
        nm(r), '$^b$' if r.dr4_astrometric_binary_cand else '', r.P_h, '' if r.P_source == 'LCDB' else '$^G$', r.n, r.rho_med, r.D_eq, r.e_Deq_cal,
        r.ba, e1(r.e_ba), r.ca, '$^\\dagger$' if cbb else '$\\pm$%.2f' % e1(r.e_ca), r.lam, r.bet, r.dchi2, f0(r.dchi2_opp_scan),
        f0(r.D_SPHERE), f0(sep), '' if np.isfinite(r.sep_LCDB) or not np.isfinite(sep) else '$^D$'))
open('paper/tab_shapes.tex', 'w').write('\n'.join(L) + '\n')

# injections (Table 2): detected = FAP <= 0.002 threshold of the real object's bin
I = pd.read_csv('inj3_1.csv'); I = I[I.number_mp.isin(F.number_mp)].copy()
I['psep'] = [axsep(*x) for x in zip(I.lam, I.bet, I.lam_true, I.bet_true)]
I['sig'] = I.dchi2 > I.number_mp.map(F.set_index('number_mp').thr_002)
L = []
for lo, hi, lab in [(0, 0.25, '$<0.25$'), (0.25, 0.35, '0.25--0.35'), (0.35, 0.5, '0.35--0.5'), (0.5, 10, '$\\ge0.5$')]:
    k = (I.rho_med >= lo) & (I.rho_med < hi); s_ = k & I.sig
    d1 = I.sig[k & (I.ba_true < 0.7)].mean(); d2 = I.sig[k & (I.ba_true >= 0.7)].mean()
    rq = lambda x: np.sqrt((x ** 2).mean())
    L.append('%s & %d & %.2f & %.2f & %.0f & %.2f & %.2f & %.0f\\%% & $%+.0f$\\%% \\\\' % (
        lab, k.sum(), d1, d2, I.psep[s_].median(), rq(I.ba[s_] - I.ba_true[s_]), rq(I.ca[s_] - I.ca_true[s_]),
        100 * rq(I.D_eq[s_] / I.Deq_true[s_] - 1), round(100 * (np.median(I.D_eq[s_] / I.Deq_true[s_]) - 1)) + 0.0))
open('paper/tab_inject.tex', 'w').write(('\n'.join(L) + '\n').replace('$+0$', '$0$').replace('$-0$', '$0$'))

# shape-sample objects far from their reference pole (Table 5)
LC = pd.read_csv('lcdb_sidereal.csv').set_index('number_mp')
COMM = {}
try:
    COMM = dict(l.rstrip('\n').split('\t', 1) for l in open('paper/poleout_comments.tsv') if l.strip() and not l.startswith('#'))
except FileNotFoundError:
    pass
O = S[S.sep_LCDB > 30].sort_values('number_mp'); L = []
for _, r in O.iterrows():
    q = LC.loc[r.number_mp]; sols = [(q['L%d' % i], q['B%d' % i]) for i in (1, 2, 3, 4) if np.isfinite(q['L%d' % i])]
    smir = min(axsep(r.lam, r.bet, (l + 180) % 360, b) for l, b in sols)
    L.append('%s & %.2f & %.0f & %s & %.0f & %.0f & %s & %s & %s & %s \\\\' % (
        nm(r), r.rho_med, r.dchi2, r.ref_LCDB_pole.replace('&', '\\&').replace('Hanus', 'Hanu\\v{s}').replace('Durech', '\\v{D}urech'), r.sep_LCDB, smir, f0(r.sep_D23), f0(r.sep_DR4), f0(r.dchi2_mirror),
        COMM.get(str(r.number_mp), '')))
open('paper/tab_poleout.tex', 'w').write('\n'.join(L) + '\n')
print('pole outliers:', ', '.join(O.name))

# moons: all transits (no 5-sigma cut); standard error of the median = 1.2533 * sigma / sqrt(N), sigma from the MAD
T = pd.read_csv('transits_with_radius.csv'); T = T[T.type == 2]
true = {'ariel': (578.9, 'T88'), 'umbriel': (584.7, 'T88'), 'titania': (788.9, 'T88'), 'oberon': (761.4, 'T88'), 'miranda': (235.8, 'T88'),
        'iapetus': (734.5, 'T10'), 'hyperion': (135.0, 'T10'), 'phoebe': (106.5, 'T10'), 'enceladus': (252.1, 'T10'), 'himalia': (67.0, 'P03')}
order = ['ariel', 'umbriel', 'titania', 'oberon', 'iapetus', 'himalia', 'hyperion', 'phoebe', 'enceladus', 'miranda']
L = []
for k in order:
    o = T[T.name == k]; r = o.R_km; t, src = true[k]
    se = 1.2533 * 1.4826 * np.median(np.abs(r - r.median())) / np.sqrt(len(r))
    L.append('%s & %d & %d & %.2f & %.1f & %.0f$\\pm$%.0f & %.1f & %s & %.3f \\\\' % (k.title(), len(o), (o.rho > 5 * o.rho_err).sum(), o.rho.median(), o.Delta.median(), r.median(), se, t, src, r.median() / t))
open('paper/tab_moons.tex', 'w').write('\n'.join(L) + '\n')
# public catalogue
cols = ['number_mp', 'name', 'P_source', 'P_h', 'P_DR4', 'P_LCDB', 'drift_rot', 'n', 'n5', 'rho_med', 'snr_med', 'r_helio', 'a', 'b', 'c', 'e_a', 'ba', 'e_ba', 'cb', 'e_cb', 'ca', 'e_ca',
        'D_eq', 'e_Deq', 'e_Deq_cal', 's_rho', 'D_sph', 'lam', 'bet', 'e_lam', 'e_bet', 'chi2_ell', 'chi2_sph', 'dchi2', 'dchi2_opp', 'dchi2_opp_scan', 'dchi2_mirror', 'fap',
        'significant', 'size_ok', 'shape_ok', 'albedo_warn', 'sys_floor', 'sep_DR4', 'sep_DR4_mirror', 'ba_DR4', 'sep_D23', 'sep_LCDB', 'ref_LCDB_pole', 'class_LCDB_pole',
        'D_SPHERE', 'D_w', 'pV', 'D_a', 'pV_a', 'dr4_astrometric_binary_cand']
C = F[cols].copy()
C.rename(columns={'D_w': 'D_NEOWISE', 'pV': 'pV_NEOWISE', 'D_a': 'D_AKARI', 'pV_a': 'pV_AKARI'}).to_csv('gaia_dr4_angular_size_shapes.csv', index=False, float_format='%.6g')
print(len(S), 'shape rows;', len(C), 'catalogue rows')
