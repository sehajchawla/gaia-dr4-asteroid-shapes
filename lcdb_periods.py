"""Extract the most precise sidereal period per asteroid from the LCDB spin-axis table (Warner et al. 2009, Oct 2023 release)."""
import re, sys, numpy as np, pandas as pd
src = sys.argv[1]
L = open(src, encoding='latin-1').read().splitlines()
hdr = next(l for l in L if l.startswith('Number') and 'Sid Per' in l); i0 = hdr.index('Sid Per') - 2
rows, cur = {}, None
poles = {}
for l in L:
    m = re.match(r'^\s*(\d+)\s+(?:\*\s+)?\S', l)
    if m and len(l) > 40 and not l.startswith(' ' * 10): cur = int(m.group(1)); continue
    if cur is None or len(l) < i0: continue
    s = l[i0:i0 + 14].strip()
    try: p = float(s)
    except ValueError: p = float('nan')
    nd = len(s.split('.')[1]) if '.' in s else 0
    ref = l[10:40].strip()
    j0 = hdr.index('L1') - 2  # four (lambda, beta) pairs in fixed 6-character columns L1 B1 ... L4 B4
    pol = []
    for f in range(8):
        try: pol.append(float(l[j0 + 6 * f:j0 + 6 * f + 6]))
        except ValueError: pol.append(float('nan'))
    for k in (0, 2, 4, 6):  # LCDB null codes: lambda = -1, beta = -99 mean "no pole"
        if pol[k] == -1 or (pol[k + 1] is not None and abs(pol[k + 1]) >= 90): pol[k] = pol[k + 1] = float('nan')
    yr = int((re.findall(r'(\d{4})', ref) or ['0'])[0])
    if np.isfinite(pol[0]) and np.isfinite(pol[1]): poles.setdefault(cur, []).append((ref, yr, pol))
    if not np.isfinite(p) or nd < 4: continue
    if cur not in rows or (yr, nd) > (rows[cur][3], rows[cur][1]): rows[cur] = (p, nd, ref, yr, *pol)
# reference pole: adaptive optics / spacecraft first, then the most recent non-Gaia solution, then Gaia-photometry solutions
AO = ('Vernazza', 'Viikinkoski', 'Carry', 'Marsset', 'Ferrais', 'Fetick', 'Hanus 2017', 'Park 2016', 'Russell', 'Marchis', 'Descamps', 'Sierks', 'Preusker', 'Thomas 2005', 'Hanus 2013c')
GAIA = ('Martikainen', 'Cellino', 'Durech 2018d', 'Durech 2019', 'Durech 2023')  # Gaia photometry: Durech & Hanus 2018 (DR2), Durech 2019 (DR2 + Lowell)
def pclass(ref): return 0 if any(ref.startswith(a) for a in AO) else (2 if any(ref.startswith(g) for g in GAIA) else 1)
best = {k: min(v, key=lambda e: (pclass(e[0]), -e[1])) for k, v in poles.items()}
df = pd.DataFrame([(k, v[0], v[1], v[2], *v[4:]) for k, v in rows.items()], columns=['number_mp', 'P_sid_h', 'ndec', 'ref', 'L1', 'B1', 'L2', 'B2', 'L3', 'B3', 'L4', 'B4'])
for c in ('L1', 'B1', 'L2', 'B2', 'L3', 'B3', 'L4', 'B4'): df[c] = np.nan
df['pole_ref'] = ''; df['pole_class'] = np.nan
allk = sorted(set(df.number_mp) | set(best))
df = df.set_index('number_mp').reindex(allk)
for k, (ref, yr, pol) in best.items():
    df.loc[k, ['L1', 'B1', 'L2', 'B2', 'L3', 'B3', 'L4', 'B4']] = pol; df.loc[k, 'pole_ref'] = ref; df.loc[k, 'pole_class'] = pclass(ref)
df = df.reset_index().rename(columns={'index': 'number_mp'})
df.to_csv('lcdb_sidereal.csv', index=False); print(len(df), 'objects with sidereal periods')
print(df[df.number_mp.isin([1, 2, 3, 4, 7, 16, 21, 52, 704, 216])].to_string(index=False))
