"""Replace rows of null3_*.csv / inj3_*.csv with refits from the corresponding *_patch.csv files (written by
shapefit3.py with PATCH=...), and delete the patch files. With --fits, also replace rows of fits3.csv with the subset
refit fits3_test.csv (written by `shapefit3.py N1 N2 ...`); without it, fits3_test.csv is left alone."""
import glob, os, sys, pandas as pd
pairs = [(p, p.replace('_patch', '')) for p in glob.glob('*3_*_patch.csv')]
if '--fits' in sys.argv[1:]: pairs = [('fits3_test.csv', 'fits3.csv')] + pairs
for src, dst in pairs:
    if not os.path.exists(src): continue
    if not os.path.exists(dst): os.rename(src, dst); print(dst, 'created'); continue
    P = pd.read_csv(src); D = pd.read_csv(dst)
    D = pd.concat([D[~D.number_mp.isin(P.number_mp)], P[D.columns.intersection(P.columns)]]).sort_values('number_mp')
    D.to_csv(dst, index=False); os.remove(src); print(dst, 'patched', len(P), 'rows ->', len(D), '(from', src + ')')
