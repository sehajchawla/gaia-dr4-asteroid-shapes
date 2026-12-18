"""Per-transit along-scan (AL) motion of the target during one CCD crossing ("smear"), estimated from the
nearest other transit of the same object (the two fields of view are observed 106.5 min apart; nearest transit within 5 d)."""
import numpy as np, pandas as pd
PIXMAS = 58.933; TCCD = 4.4157  # s, CCD crossing time
T = pd.read_csv('transits_with_radius.csv').sort_values(['source_id', 'ep']).reset_index(drop=True)
L = np.full(len(T), np.nan); LAC = np.full(len(T), np.nan); RATE = np.full(len(T), np.nan)
for sid, o in T.groupby('source_id'):
    i = o.index.values; t = o.ep.values; ra = np.radians(o.ra.values); de = np.radians(o.dec.values)
    for k in range(len(i)):
        d = np.abs(t - t[k]); d[k] = np.inf; j = np.argmin(d)
        if d[j] > 5.0: continue
        dt = (t[j] - t[k]) * 86400.0
        dx = (ra[j] - ra[k] + np.pi) % (2 * np.pi) - np.pi
        vE = dx * np.cos(de[k]) / dt; vN = (de[j] - de[k]) / dt  # rad/s
        pa = np.radians(o.pa_scan.values[k])
        al = vE * np.sin(pa) + vN * np.cos(pa); ac = vE * np.cos(pa) - vN * np.sin(pa)
        m = 206264806.0 * TCCD / PIXMAS  # rad/s -> pixels per CCD crossing
        L[i[k]] = abs(al) * m; LAC[i[k]] = abs(ac) * m; RATE[i[k]] = np.hypot(vE, vN) * 206264806.0
T['smear_al'] = L; T['smear_ac'] = LAC; T['rate_mas_s'] = RATE
T.to_csv('transits_with_radius.csv', index=False)
print('transits with smear estimate: %.3f' % np.isfinite(L).mean(), ' median AL smear (px) %.3f' % np.nanmedian(L))
