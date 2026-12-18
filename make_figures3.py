"""Figures for the revised paper (catalog3.csv, null3_*, inj3_*)."""
import numpy as np, pandas as pd, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7, 'savefig.bbox': 'tight', 'savefig.dpi': 200})
C = dict(blue='#2a6fbb', orange='#d9822b', green='#3a9a5b', red='#c0392b', grey='#888888', purple='#7d4fa8', dark='#222222')
OUT = 'paper/figures/'
F = pd.read_csv('catalog3.csv')
T = pd.read_csv('transits_with_radius.csv')
REL = (F.rho_med >= 0.35)  # regime in which shapes and poles are validated (see paper)

# ---- Fig 1: calibration (moons ratio vs rho; SPHERE ratio vs D)
true = {'ariel': 578.9, 'umbriel': 584.7, 'titania': 788.9, 'oberon': 761.4, 'iapetus': 734.5, 'himalia': 67.0, 'hyperion': 135.0, 'phoebe': 106.5}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9)); fig.subplots_adjust(wspace=0.3)
for k, rt in true.items():
    o = T[(T.type == 2) & (T.name == k)]; r = o.R_km; se = 1.2533 * 1.4826 * np.median(np.abs(r - r.median())) / np.sqrt(len(r))
    ax[0].errorbar(o.rho.median(), r.median() / rt, yerr=se / rt, fmt='o', color=C['blue'], ms=4, lw=.8)
    off = {'titania': (4, -9), 'oberon': (-30, -9), 'ariel': (-24, 3), 'umbriel': (4, 3), 'iapetus': (-34, 3)}.get(k, (4, 2))
    ax[0].annotate(k.capitalize(), (o.rho.median(), r.median() / rt), xytext=off, textcoords='offset points', fontsize=6.5)
ax[0].axhline(1, color='k', lw=.7); ax[0].set_xscale('log'); ax[0].minorticks_off(); ax[0].set_xticks([0.3, 0.5, 1, 2]); ax[0].set_xticklabels(['0.3', '0.5', '1', '2'])
ax[0].set_xlabel('Median apparent radius $\\rho_{\\rm med}$ (AL pixels)'); ax[0].set_ylabel('$R_{\\rm Gaia}/R_{\\rm ref}$'); ax[0].set_title('(a) Planetary satellites (median radius)', fontsize=8.5)
V = F.dropna(subset=['D_SPHERE']).copy(); q = V.D_eq / V.D_SPHERE
e = q * np.sqrt((V.e_Deq_cal / V.D_eq) ** 2 + (V.e_D_SPHERE / V.D_SPHERE) ** 2)
ax[1].errorbar(V.D_SPHERE, q, yerr=e, fmt='o', ms=3.5, color=C['blue'], lw=.7, label='ellipsoid $D_{\\rm eq}$')
ax[1].scatter(V.D_SPHERE, V.D_sph / V.D_SPHERE, s=10, facecolors='none', edgecolors=C['orange'], lw=.8, label='sphere fit')
OFF = {'kleopatra': (5, 2), 'kalliope': (6, -1), 'ceres': (-18, 7), 'vesta': (-8, -11), 'pallas': (-14, 7)}
for _, r in V.iterrows():
    if r['name'] in OFF:
        ax[1].annotate(r['name'].capitalize(), (r.D_SPHERE, r.D_eq / r.D_SPHERE), xytext=OFF[r['name']], textcoords='offset points', fontsize=6.5)
ax[1].set_ylim(0.85, 1.38)
ax[1].axhline(1, color='k', lw=.7); ax[1].set_xscale('log'); ax[1].set_xticks([100, 200, 500, 1000]); ax[1].set_xticklabels(['100', '200', '500', '1000'])
ax[1].set_xlabel('SPHERE diameter (km)'); ax[1].set_ylabel('$D_{\\rm Gaia}/D_{\\rm SPHERE}$'); ax[1].legend(loc='upper right'); ax[1].set_title('(b) SPHERE asteroids', fontsize=8.5)
fig.savefig(OUT + 'fig_validation.pdf'); plt.close()

# ---- Fig 2: ratio to thermal vs predicted apparent radius, with and without the 5-sigma cut
M = pd.read_csv('merged.csv').drop_duplicates('number_mp')
A = T[T.type == 3].groupby('number_mp').agg(R_all=('R_km', 'median'), rho_all=('rho', 'median'))
A5 = T[(T.type == 3) & (T.rho > 5 * T.rho_err)].groupby('number_mp').R_km.median().rename('R_5')
A = A.join(A5).join(M.set_index('number_mp')[['D_w', 'D_a']]); A['Dref'] = A.D_w.fillna(A.D_a); A = A.dropna(subset=['Dref'])
A['rho_pred'] = A.rho_all * A.Dref / (2 * A.R_all)
bins = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, 3.5])
BB = []
fig, ax = plt.subplots(figsize=(3.5, 2.9))
for col, lab, c in (('R_5', 'transits $>5\\sigma$ only', C['orange']), ('R_all', 'all transits', C['blue'])):
    qq = 2 * A[col] / A.Dref; mid, med, lo_, hi_ = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (A.rho_pred >= lo) & (A.rho_pred < hi) & qq.notna()
        if k.sum() >= 8:
            v = qq[k].values; bs = [np.median(np.random.default_rng(i).choice(v, len(v))) for i in range(300)]
            mid.append(np.sqrt(lo * hi)); med.append(np.median(v)); lo_.append(np.percentile(bs, 16)); hi_.append(np.percentile(bs, 84))
            BB.append(dict(sample=col, lo=lo, hi=hi, n=int(k.sum()), median=np.median(v)))
    ax.fill_between(mid, lo_, hi_, color=c, alpha=.25, lw=0); ax.plot(mid, med, 'o-', color=c, ms=3, label=lab)
ax.axhline(1, color='k', lw=.7); ax.axvline(0.25, color=C['grey'], ls=':', lw=.8)
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.3, 0.5, 1, 2]); ax.set_xticklabels(['0.1', '0.2', '0.3', '0.5', '1', '2']); ax.minorticks_off()
ax.set_xlabel('Apparent radius predicted from thermal $D$ (pixels)'); ax.set_ylabel('$D_{\\rm Gaia}/D_{\\rm thermal}$ (median radius)'); ax.legend(loc='upper right')
ax.set_ylim(0.7, 2.2); fig.savefig(OUT + 'fig_bias.pdf'); plt.close()
pd.DataFrame(BB).to_csv('bias_bins.csv', index=False)  # binned medians quoted in the text
print('Fig 2 sample:', len(A), 'objects')

# ---- Fig 3: observed vs predicted AL half-width for three bodies
import shapefit3 as S3
S3.KEEP = {}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5)); RNG = []
for a_, n in zip(ax, (216, 624, 2)):
    o = S3.T[S3.T.number_mp == n].sort_values('ep'); r = F[F.number_mp == n].iloc[0]
    P = r.P_h / 24; t = o.ep.values - o.Delta.values / S3.C_AU_D; U = S3.scan_vectors(o); g = 1 / (o.Delta.values * S3.AU) / S3.PIX
    m = S3.model([r.a, r.ba, r.cb, r.phi0, np.radians(r.lam), np.radians(r.bet)], t, U, P, g) / g
    G_ = o.g.values; cf = np.polyfit(G_, np.log(o.rho_err.values), 1) if np.ptp(G_) > 0.3 else [0, np.log(np.median(o.rho_err))]
    R0 = np.median(o.rho.values / g)
    y = o.rho.values / g; ey = np.sqrt(np.exp(np.polyval(cf, G_)) ** 2 + (r.sys_floor * R0 * g) ** 2) / g  # errors used in the fit
    a_.errorbar(m, y, yerr=ey, fmt='o', ms=2.5, color=C['dark'], lw=.6)
    RNG.append(dict(number_mp=n, name=r['name'], ratio_max_min=m.max() / m.min(), rms_rel=np.std(m) / np.mean(m)))
    lim = [min(m.min(), y.min()) * 0.93, max(m.max(), y.max()) * 1.05]
    a_.plot(lim, lim, color=C['red'], lw=.9); a_.axhline(r.D_sph / 2, color=C['blue'], lw=.8, ls='--')
    a_.set_xlim(lim); a_.set_ylim(lim); a_.set_title('(%d) %s' % (n, r['name'].capitalize()), fontsize=8.5)
    a_.set_xlabel('Model AL half-width (km)')
ax[0].set_ylabel('Observed AL half-width (km)')
fig.savefig(OUT + 'fig_fits.pdf'); plt.close()
pd.DataFrame(RNG).to_csv('fig_fits_ranges.csv', index=False)  # quoted in the caption of Fig. 3

# ---- Fig 4: null distributions per bin of apparent radius
N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('null3_*.csv'))]); N = N[N.number_mp.isin(F.number_mp)]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
RB = [0, 0.25, 0.35, 0.5, 10]; labs = ['$\\rho_{\\rm med}<0.25$', '$0.25\\leq\\rho_{\\rm med}<0.35$', '$0.35\\leq\\rho_{\\rm med}<0.5$', '$\\rho_{\\rm med}\\geq0.5$']
b = np.logspace(-1, 3.4, 40)
for i, a_ in enumerate(ax):
    nn = N[(N.rho_med >= RB[i]) & (N.rho_med < RB[i + 1])]; ff = F[(F.rho_med >= RB[i]) & (F.rho_med < RB[i + 1])]
    a_.hist(nn.dchi2.clip(0.1), bins=b, histtype='stepfilled', color=C['grey'], alpha=.5, density=True, label='spheres')
    a_.hist(ff.dchi2.clip(0.1), bins=b, histtype='step', color=C['blue'], lw=1.2, density=True, label='data')
    a_.set_xscale('log'); a_.set_yscale('log'); a_.set_title(labs[i], fontsize=8); a_.set_xlabel('$\\Delta\\chi^2$')
ax[0].set_ylabel('Density (unit area)'); ax[0].legend(loc='lower left')
fig.savefig(OUT + 'fig_null.pdf'); plt.close()

# ---- Fig 5: pole agreement (LCDB, D23, DR4); random baseline drawn against each object's actual reference-pole set
L = pd.read_csv('lcdb_sidereal.csv').set_index('number_mp'); SPn = pd.read_csv('spins_full.csv').drop_duplicates('number_mp').set_index('number_mp')
def ev(l, b): l, b = np.radians(l), np.radians(b); return np.c_[np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)]
def rand_sep(nums, getpoles, ndraw=300):
    rng = np.random.default_rng(1); out = []
    for n in nums:
        P = [q for q in getpoles(n) if np.all(np.isfinite(q))]
        if not P: continue
        v = rng.normal(size=(ndraw, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        out.append(np.min([np.degrees(np.arccos(np.clip(np.abs(v @ ev(*q)[0]), 0, 1))) for q in P], axis=0))
    return np.concatenate(out)
def lcdb_p(n): x = L.loc[n] if n in L.index else None; return [] if x is None else [(x['L%d' % i], x['B%d' % i]) for i in (1, 2, 3, 4)]
def dr4_p(n): x = SPn.loc[n] if n in SPn.index else None; return [] if x is None else [(x.pole_long, x.pole_lat), (x.pole_long2, x.pole_lat2)]
exec(open('compare.py').read().split('S=pd.read_csv')[0])  # vz()
D23 = vz('lit/J_A_A_675_A24.tsv'); D23['num'] = pd.to_numeric(D23.Number, errors='coerce')
D23 = D23.dropna(subset=['num']).drop_duplicates('num').set_index('num')
for c_ in ('lambda1', 'beta1', 'lambda2', 'beta2'): D23[c_] = pd.to_numeric(D23[c_], errors='coerce')
def d23_p(n): x = D23.loc[n] if n in D23.index else None; return [] if x is None else [(x.lambda1, x.beta1), (x.lambda2, x.beta2)]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
b = np.arange(0, 91, 7.5); SO = F.shape_ok; OT = F.significant & ~F.shape_ok
for a_, col, lab, gp in ((ax[0], 'sep_LCDB', '(a) LCDB reference pole', lcdb_p), (ax[1], 'sep_D23', '(b) Ďurech & Hanuš (2023)', d23_p), (ax[2], 'sep_DR4', '(c) Gaia DR4 photometric pole', dr4_p)):
    s1 = F[SO][col].dropna(); s2 = F[OT][col].dropna()
    a_.hist(s1, bins=b, density=True, histtype='stepfilled', color=C['blue'], alpha=.6, label='shape sample (N=%d)' % len(s1))
    a_.hist(s2, bins=b, density=True, histtype='step', color=C['orange'], lw=1.2, label='other significant (N=%d)' % len(s2))
    rs = rand_sep(F[SO & F[col].notna()].number_mp, gp)
    a_.hist(rs, bins=b, density=True, histtype='step', color='k', ls=':', label='random axes')
    a_.set_xlabel('Spin-axis separation (deg)'); a_.set_title(lab, fontsize=8.5); a_.legend(loc='upper right', fontsize=6)
ax[0].set_ylabel('Density (unit area)'); fig.savefig(OUT + 'fig_poles.pdf'); plt.close()

# ---- Fig 6: axis ratios
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax[0].errorbar(V.ca_SPHERE, V.ca, xerr=V.e_ca_SPHERE, yerr=V.e_ca, fmt='o', ms=3.5, color=C['blue'], lw=.7)
ax[0].plot([.15, 1], [.15, 1], 'k-', lw=.7); ax[0].set_xlabel('$c/a$ (SPHERE)'); ax[0].set_ylabel('$c/a$ (Gaia angular sizes)')
for _, r in V.iterrows():
    if r['name'] in ('kleopatra', 'ceres', 'vesta', 'sylvia', 'eugenia'):
        ax[0].annotate(r['name'].capitalize(), (r['ca_SPHERE'], r.ca), xytext=(3, -8), textcoords='offset points', fontsize=6.5)
s = F[F.shape_ok].dropna(subset=['ba_DR4'])
ax[1].scatter(s.ba_DR4, s.ba, s=12, color=C['blue'], label='shape sample (N=%d)' % len(s))
for _, r_ in s.assign(d=(s.ba - s.ba_DR4).abs()).nlargest(3, 'd').iterrows():
    ax[1].annotate(r_['name'].title(), (r_.ba_DR4, r_.ba), fontsize=6, xytext=(3, -2), textcoords='offset points')
ax[1].plot([.2, 1], [.2, 1], 'k-', lw=.7); ax[1].set_xlabel('$b/a$ (DR4 photometric inversion)'); ax[1].set_ylabel('$b/a$ (Gaia angular sizes)'); ax[1].legend(loc='upper left')
ax[0].set_title('(a) $c/a$ against SPHERE', fontsize=9); ax[1].set_title('(b) $b/a$ against DR4', fontsize=9)
fig.savefig(OUT + 'fig_axes.pdf'); plt.close()

# ---- Fig 7: injection-recovery
I = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('inj3_*.csv'))]) if glob.glob('inj3_*.csv') else None
if I is not None:
    def sep(l1, b1, l2, b2):
        v1 = np.c_[np.cos(np.radians(b1)) * np.cos(np.radians(l1)), np.cos(np.radians(b1)) * np.sin(np.radians(l1)), np.sin(np.radians(b1))]
        v2 = np.c_[np.cos(np.radians(b2)) * np.cos(np.radians(l2)), np.cos(np.radians(b2)) * np.sin(np.radians(l2)), np.sin(np.radians(b2))]
        return np.degrees(np.arccos(np.clip(np.abs((v1 * v2).sum(1)), 0, 1)))
    I = I[I.number_mp.isin(F.number_mp)].copy(); I['psep'] = sep(I.lam, I.bet, I.lam_true, I.bet_true)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rb = np.array([0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 3.5]); mid = np.sqrt(rb[:-1] * rb[1:])
    for amp, c, lab in ((I.ba_true < 0.7, C['blue'], 'injected $b/a<0.7$'), (I.ba_true >= 0.7, C['orange'], 'injected $b/a\\geq0.7$')):
        med = [I[amp & (I.rho_med >= lo) & (I.rho_med < hi)].psep.median() for lo, hi in zip(rb[:-1], rb[1:])]
        ax[0].plot(mid, med, 'o-', color=c, ms=3, label=lab)
    ax[0].axhline(60, color='k', ls=':', lw=.7); ax[0].set_xscale('log'); ax[0].set_xticks([0.2, 0.3, 0.5, 1, 2]); ax[0].set_xticklabels(['0.2', '0.3', '0.5', '1', '2']); ax[0].minorticks_off()
    ax[0].set_xlabel('Median apparent radius (pixels)'); ax[0].set_ylabel('Median pole error (deg)'); ax[0].legend(loc='upper right')
    k = I.rho_med >= 0.35
    ax[1].scatter(I.ba_true[k], I.ba[k], s=4, color=C['blue'], alpha=.5); ax[1].plot([.3, 1], [.3, 1], 'k-', lw=.7)
    ax[1].set_xlabel('Injected $b/a$'); ax[1].set_ylabel('Recovered $b/a$ ($\\rho_{\\rm med}\\geq0.35$)')
    ax[0].set_title('(a) Spin-axis error', fontsize=9); ax[1].set_title('(b) Equatorial elongation', fontsize=9)
    fig.savefig(OUT + 'fig_inject.pdf'); plt.close()
print('figures done')
