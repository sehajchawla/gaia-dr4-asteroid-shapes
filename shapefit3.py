"""Free-pole triaxial-ellipsoid fit to Gaia DR4 along-scan angular sizes (revised method).

Design choices:
  * all transits are used (a 5-sigma cut on the measured value would bias faint objects upward);
  * transit weights come from a per-object smooth model of the formal error as a function of G, plus a
    fractional floor applied to the sphere prediction, so the weights do not depend on the measured value;
  * the period is the LCDB sidereal period when one exists, otherwise the DR4 period;
  * only grid starts are used (the DR4 poles are not used as starting points);
  * uncertainties on D_eq, b/a, c/a come from the full covariance matrix;
  * the best solutions with the opposite sense of rotation and near the mirror axis (lambda+180, beta)
    are refined as well, and their chi2 differences are reported.
Modes:  python3 shapefit3.py                -> fits3.csv
        python3 shapefit3.py null SEED      -> null3_SEED.csv   (noisy sphere with the object's own errors)
        python3 shapefit3.py inject SEED    -> inj3_SEED.csv    (noisy random ellipsoid, then refit)
        python3 shapefit3.py N1 N2 ...      -> fits3_test.csv
"""
import numpy as np, pandas as pd, sys, os
from scipy.optimize import least_squares
from multiprocessing import Pool
sys.path.insert(0, '.')
from geom import REQ2ECL, spin_frame, fib_sphere

PIX = 58.933e-3 / 206264.806; AU = 1.495978707e8; C_AU_D = 173.144633
T = pd.read_csv('transits_with_radius.csv')
SP = pd.read_csv('spins_full.csv').drop_duplicates('number_mp').set_index('number_mp')
LC = pd.read_csv('lcdb_sidereal.csv').drop_duplicates('number_mp').set_index('number_mp')
GL, GB = fib_sphere(400)
GK, GX0, GY0 = spin_frame(GL, GB)
BA = np.linspace(0.3, 1.0, 15); CB = np.array([0.55, 0.7, 0.85, 1.0]); PH = np.radians(np.arange(0, 180, 7.5))
LB = np.array([1, 0.2, 0.15, -50, -10, -np.pi / 2]); UB = np.array([5000, 1, 1, 50, 20, np.pi / 2])
MODE, SEED = 'fit', 0
KSMEAR = 0.04


def scan_vectors(o):
    ra, de, pa = np.radians(o.ra.values), np.radians(o.dec.values), np.radians(o.pa_scan.values)
    N = np.c_[-np.sin(de) * np.cos(ra), -np.sin(de) * np.sin(ra), np.cos(de)]
    E = np.c_[-np.sin(ra), np.cos(ra), np.zeros_like(ra)]
    return (np.cos(pa)[:, None] * N + np.sin(pa)[:, None] * E) @ REQ2ECL.T


def h_unit(ux0, uy0, uz, ba, cb, phi):
    ux = np.cos(phi) * ux0 + np.sin(phi) * uy0
    uy = -np.sin(phi) * ux0 + np.cos(phi) * uy0
    return np.sqrt(ux ** 2 + (ba * uy) ** 2 + (ba * cb * uz) ** 2)


def model(p, t, U, P, g):
    a, ba, cb, phi0, lam, bet = p
    k, x0, y0 = [v[0] for v in spin_frame(lam, bet)]
    return a * h_unit(U @ x0, U @ y0, U @ k, ba, cb, phi0 + 2 * np.pi * t / P) * g


def kvec(lam, bet):
    return np.array([np.cos(bet) * np.cos(lam), np.cos(bet) * np.sin(lam), np.sin(bet)])


def choose_period(num):
    if num in LC.index and np.isfinite(LC.loc[num, 'P_sid_h']):
        return float(LC.loc[num, 'P_sid_h']), 'LCDB'
    if num in SP.index and np.isfinite(SP.loc[num, 'spin_period']):
        return abs(float(SP.loc[num, 'spin_period'])), 'DR4'
    return np.nan, ''


def grid_search(y, sig, t, U, P, g):
    w = 1 / sig ** 2
    UX0, UY0, UZ = GX0 @ U.T, GY0 @ U.T, GK @ U.T
    phi = PH[:, None] + 2 * np.pi * t[None, :] / P
    c, s = np.cos(phi)[None], np.sin(phi)[None]
    ux = c * UX0[:, None] + s * UY0[:, None]; uy = -s * UX0[:, None] + c * UY0[:, None]
    ux2, uy2, uz2 = ux ** 2, uy ** 2, (UZ ** 2)[:, None]
    best = np.full(len(GL), np.inf); arg = [None] * len(GL)
    for ba in BA:
        for cb in CB:
            H = np.sqrt(ux2 + ba * ba * uy2 + (ba * cb) ** 2 * uz2) * g
            a = (H * y * w).sum(-1) / (H * H * w).sum(-1)
            chi = ((y - a[..., None] * H) ** 2 * w).sum(-1)
            j = chi.argmin(1); cm = chi[np.arange(len(GL)), j]
            for i in np.where(cm < best)[0]:
                arg[i] = (a[i, j[i]], ba, cb, PH[j[i]], GL[i], GB[i])
            best = np.minimum(best, cm)
    return best, arg


def refine(starts, y, sig, t, U, P, g):
    res = []
    for p0 in starts:
        p0 = np.clip(np.array(p0, float), LB + 1e-6, UB - 1e-6)
        res.append(least_squares(lambda p: (y - model(p, t, U, P, g)) / sig, p0, bounds=(LB, UB)))
    return min(res, key=lambda r: r.cost)


def fit_object(num):
    try:
        o = T[T.number_mp == num].sort_values('ep')
        if len(o) < 15: return None
        P_h, src = choose_period(num)
        if not np.isfinite(P_h): return None
        P = P_h / 24.0
        t = o.ep.values - o.Delta.values / C_AU_D
        U = scan_vectors(o); D = o.Delta.values; g = 1 / (D * AU) / PIX
        y = o.rho.values.copy(); e = o.rho_err.values; G = o.g.values
        if MODE == 'smear':  # robustness test: remove a linear along-scan smear term (K per pixel of smear)
            y = y / (1 + KSMEAR * o.smear_al.fillna(o.smear_al.median()).fillna(0).values)
        # smooth error model, independent of the measured value: log(err) linear in G
        cf = np.polyfit(G, np.log(e), 1) if np.ptp(G) > 0.3 else [0, np.log(np.median(e))]
        sig0 = np.exp(np.polyval(cf, G))
        R0 = np.median(y / g)  # robust sphere scale (km) for the floor and for simulations
        rng = np.random.default_rng(int(num) * 1009 + SEED)
        truth = {}
        if MODE in ('null', 'inject'):
            if MODE == 'null':
                ytrue = R0 * g
            else:  # random ellipsoid with the same volume-equivalent size and a random spin axis
                ba_t = rng.uniform(0.45, 0.95); cb_t = rng.uniform(0.6, 1.0)
                lam_t = rng.uniform(0, 2 * np.pi); bet_t = np.arcsin(rng.uniform(-1, 1)); ph_t = rng.uniform(0, np.pi)
                a_t = R0 / (ba_t * ba_t * cb_t) ** (1 / 3)
                ytrue = model([a_t, ba_t, cb_t, ph_t, lam_t, bet_t], t, U, P, g)
                truth = dict(ba_true=ba_t, ca_true=ba_t * cb_t, lam_true=np.degrees(lam_t), bet_true=np.degrees(bet_t), Deq_true=2 * R0)
            fsim = REAL.loc[num, 'sys_floor'] if (REAL is not None and num in REAL.index) else 0.08
            y = np.abs(ytrue + rng.normal(0, np.sqrt(sig0 ** 2 + (fsim * R0 * g) ** 2)))
        f = 0.08
        sig = np.sqrt(sig0 ** 2 + (f * R0 * g) ** 2)
        best, arg = grid_search(y, sig, t, U, P, g)
        starts = [arg[i] for i in np.argsort(best)[:6]]
        r = refine(starts, y, sig, t, U, P, g)
        for _ in range(3):  # fractional floor so that reduced chi2 of the ellipsoid = 1
            m = model(r.x, t, U, P, g); dof = max(len(y) - 6, 1)
            for f in np.linspace(0, 0.6, 601):
                if np.sum((y - m) ** 2 / (sig0 ** 2 + (f * R0 * g) ** 2)) / dof <= 1: break
            sig = np.sqrt(sig0 ** 2 + (f * R0 * g) ** 2)
            best, arg = grid_search(y, sig, t, U, P, g)
            starts = [tuple(r.x)] + [arg[i] for i in np.argsort(best)[:4]]
            r = refine(starts, y, sig, t, U, P, g)
        a, ba, cb, phi0, lam, bet = r.x; kb = kvec(lam, bet)
        chi_e = 2 * r.cost
        sph_a = np.sum(y * g / sig ** 2) / np.sum(g * g / sig ** 2); chi_s = np.sum(((y - sph_a * g) / sig) ** 2)
        # alternative solutions: opposite sense, and the mirror axis (lambda+180, beta) in either sense
        kg = np.c_[np.cos(GB) * np.cos(GL), np.cos(GB) * np.sin(GL), np.sin(GB)]
        km = kvec(lam + np.pi, bet)
        alt = {}
        for name, mask in (('opp', kg @ kb < -0.8), ('mirror', (np.abs(kg @ km) > 0.9) & (np.abs(kg @ kb) < 0.8))):
            idx = np.where(mask)[0]
            if len(idx) == 0 or (name == 'mirror' and abs(km @ kb) > 0.8): alt[name] = np.nan; continue
            st = [arg[i] for i in idx[np.argsort(best[idx])[:3]]]
            ra_ = refine(st, y, sig, t, U, P, g); ka = kvec(ra_.x[4], ra_.x[5])
            ok = (ka @ kb < -0.5) if name == 'opp' else (abs(ka @ km) > 0.8 and abs(ka @ kb) < 0.8)
            # if the refinement leaves the region there is no local minimum inside it: use the best grid value
            alt[name] = (2 * ra_.cost if ok else best[idx].min()) - chi_e
        # full covariance
        try:
            J = r.jac; cov = np.linalg.pinv(J.T @ J)
            dD = 2 * np.array([(ba * ba * cb) ** (1 / 3), a * (2 / 3) * (ba * ba * cb) ** (1 / 3) / ba, a * (1 / 3) * (ba * ba * cb) ** (1 / 3) / cb, 0, 0, 0])
            dca = np.array([0, cb, ba, 0, 0, 0])
            e_D = np.sqrt(dD @ cov @ dD); e_ca = np.sqrt(dca @ cov @ dca); err = np.sqrt(np.clip(np.diag(cov), 0, None))
        except Exception:
            e_D = e_ca = np.nan; err = np.full(6, np.nan)
        at_bound = bool(np.isclose(a, LB[0], rtol=1e-3) or np.isclose(a, UB[0], rtol=1e-3) or np.isclose(ba, LB[1], rtol=1e-3) or np.isclose(cb, LB[2], rtol=1e-3))  # recomputed in final_catalog3.py
        out = dict(number_mp=int(num), name=o.name.iloc[0], n=len(y), n5=int((o.rho > 5 * o.rho_err).sum()), P_h=P_h, P_source=src,
                   a=a, b=a * ba, c=a * ba * cb, ba=ba, cb=cb, ca=ba * cb, phi0=phi0,
                   e_a=err[0], e_ba=err[1], e_cb=err[2], e_ca=e_ca, lam=np.degrees(lam) % 360, bet=np.degrees(bet),
                   e_lam=np.degrees(err[4]), e_bet=np.degrees(err[5]), D_eq=2 * a * (ba * ba * cb) ** (1 / 3), e_Deq=e_D,
                   D_sph=2 * sph_a, chi2_ell=chi_e, chi2_sph=chi_s, dchi2=chi_s - chi_e, dchi2_opp=alt['opp'], dchi2_mirror=alt['mirror'],
                   sys_floor=f, rho_med=np.median(y), rho_med5=np.median(o.rho[o.rho > 5 * o.rho_err]) if (o.rho > 5 * o.rho_err).any() else np.nan,
                   r_helio=np.median(np.linalg.norm(o[['xg', 'yg', 'zg']].values + D[:, None] * np.c_[np.cos(np.radians(o.dec)) * np.cos(np.radians(o.ra)), np.cos(np.radians(o.dec)) * np.sin(np.radians(o.ra)), np.sin(np.radians(o.dec))], axis=1)),
                   at_bound=at_bound)
        out.update(truth)
        return out
    except Exception as ex:
        return dict(number_mp=int(num), error=repr(ex))


REAL = None
if __name__ == '__main__':
    arg = sys.argv[1:]
    nums = sorted(set(T[T.type == 3].number_mp.dropna().astype(int)))
    if arg and arg[0] in ('null', 'inject'):
        MODE, SEED = arg[0], int(arg[1])
        REAL = pd.read_csv('fits3.csv').set_index('number_mp'); nums = list(REAL.index)
        if MODE == 'inject' and len(arg) > 2: nums = nums[:int(arg[2])]
        fn = '%s3_%d.csv' % ({'null': 'null', 'inject': 'inj'}[MODE], SEED)
        if os.environ.get('PATCH'):  # null/inject only: refit these objects; merge with patch_merge.py. Real-data subsets: shapefit3.py N1 N2 ... -> fits3_test.csv
            nums = [int(x) for x in os.environ['PATCH'].split(',')]; fn = fn.replace('.csv', '_patch.csv')
    elif arg and arg[0] == 'smear':
        MODE = 'smear'; nums = [int(x) for x in arg[1:]]; fn = 'fits3_smear.csv'
    elif arg:
        nums = [int(x) for x in arg]; fn = 'fits3_test.csv'
    else:
        fn = 'fits3.csv'
    with Pool(4) as p:
        out = [r for r in p.imap_unordered(fit_object, nums, chunksize=1) if r]
    df = pd.DataFrame(out).sort_values('number_mp'); df.to_csv(fn, index=False)
    print(len(df), 'fits ->', fn, ' errors:', df['error'].notna().sum() if 'error' in df else 0)
    if fn == 'fits3_test.csv':
        print(df[[c for c in ['number_mp', 'name', 'n', 'P_source', 'D_eq', 'e_Deq', 'D_sph', 'ba', 'ca', 'lam', 'bet', 'dchi2', 'dchi2_opp', 'dchi2_mirror', 'sys_floor', 'rho_med'] if c in df]].round(2).to_string(index=False))
