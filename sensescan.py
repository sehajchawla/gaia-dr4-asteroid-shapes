"""Rotation-sense / period coupling test.
For each shape_ok object, scan the sidereal period over +-4 P^2/T in steps of 0.1 P^2/T around the adopted period (T = DR4 baseline) and,
at each trial period, find the best solution with the catalogue sense and the best with the opposite sense.
Output: sensescan.csv (dchi2 between senses after the scan, pole shift of the overall best solution)."""
import numpy as np, pandas as pd
from multiprocessing import Pool
import shapefit3 as S
C = pd.read_csv('catalog3.csv').set_index('number_mp')
TB = 2000.8  # days
KG = np.c_[np.cos(S.GB) * np.cos(S.GL), np.cos(S.GB) * np.sin(S.GL), np.sin(S.GB)]


def sep(k1, k2): return np.degrees(np.arccos(np.clip(abs(k1 @ k2), 0, 1)))


def run(num):
    r0 = C.loc[num]; o = S.T[S.T.number_mp == num].sort_values('ep')
    P0 = r0.P_h / 24; t = o.ep.values - o.Delta.values / S.C_AU_D
    U = S.scan_vectors(o); g = 1 / (o.Delta.values * S.AU) / S.PIX; y = o.rho.values; G = o.g.values
    cf = np.polyfit(G, np.log(o.rho_err.values), 1) if np.ptp(G) > 0.3 else [0, np.log(np.median(o.rho_err))]
    sig0 = np.exp(np.polyval(cf, G)); R0 = np.median(y / g)
    sig = np.sqrt(sig0 ** 2 + (r0.sys_floor * R0 * g) ** 2)
    kb = S.kvec(np.radians(r0.lam), np.radians(r0.bet))
    best = {'same': (np.inf, None, None, np.nan), 'opp': (np.inf, None, None, np.nan)}; chi_P0 = np.inf
    for x in np.linspace(-4, 4, 81):
        P = P0 * (1 + x * P0 / TB)
        b, arg = S.grid_search(y, sig, t, U, P, g)
        for name, mask in (('same', KG @ kb > 0.5), ('opp', KG @ kb < -0.5)):
            idx = np.where(mask)[0]; st = [arg[i] for i in idx[np.argsort(b[idx])[:3]]]
            r = S.refine(st, y, sig, t, U, P, g); k = S.kvec(r.x[4], r.x[5])
            if (k @ kb > 0) == (name == 'same') and 2 * r.cost < best[name][0]: best[name] = (2 * r.cost, P * 24, k, x)
            if name == 'same' and abs(x) < 1e-9 and (k @ kb > 0): chi_P0 = min(chi_P0, 2 * r.cost)
    (cs, Ps, ks, xs), (co, Po, ko, xo) = best['same'], best['opp']
    kbest = ks if cs <= co else ko
    return dict(number_mp=num, name=r0['name'], P_h=r0.P_h, chi_same=cs, P_same=Ps, chi_opp=co, P_opp=Po,
                x_same=xs, x_opp=xo, chi_same_P0=chi_P0, gain_same=chi_P0 - cs,
                dchi2_opp_scan=co - cs, pole_shift_same=sep(ks, kb), pole_shift_opp=sep(ko, kb), pole_shift_best=sep(kbest, kb), best_is_opp=co < cs,
                dchi2_opp_fixed=r0.dchi2_opp)


if __name__ == '__main__':
    nums = list(C.index[C.shape_ok])
    with Pool(4) as p: out = p.map(run, nums, chunksize=1)
    D = pd.DataFrame(out); D.to_csv('sensescan.csv', index=False)
    print(len(D), 'objects; best solution flips sense:', D.best_is_opp.sum(), '; dchi2_opp<9 after scan:', (D.dchi2_opp_scan < 9).sum(),
          '; fixed-P:', (D.dchi2_opp_fixed < 9).sum(), '; median axis shift (same sense)', D.pole_shift_same.median().round(1))
    print(D[D.name.isin(['ceres', 'vesta', 'pallas', 'kleopatra', 'hektor'])].round(2).to_string(index=False))
