#!/bin/bash
# Full pipeline, in order. Inputs: see get_data.py (already included in this repository).
set -e
python3 radii.py                 # distances, per-transit radii in km, moon calibration -> transits_with_radius.csv, object_radii.csv
python3 smear.py                 # along-scan smear per transit (added to transits_with_radius.csv)
python3 compare.py               # sphere/median sizes vs SPHERE, NEOWISE, AKARI -> merged.csv
python3 lcdb_periods.py lit/lcdb_spinaxis_oct2023.txt   # LCDB sidereal periods and poles -> lcdb_sidereal.csv
python3 shapefit3.py             # free-pole ellipsoid fits, all transits -> fits3.csv            (~40 min on 4 cores)
for s in 1 2 3; do python3 shapefit3.py null $s; done      # sphere simulations -> null3_{1,2,3}.csv
python3 shapefit3.py inject 1    # injected ellipsoids -> inj3_1.csv
python3 shapefit3.py smear $(python3 -c "import pandas as pd;exec(open('compare.py').read().split('S=pd.read_csv')[0]);V=vz('lit/J_A_A_654_A56.tsv');print(' '.join(str(int(x)) for x in pd.to_numeric(V.Num,errors='coerce').dropna()))")  # smear robustness -> fits3_smear.csv
# PATCH=N1,N2,... restricts the null/inject modes to those objects (output *_patch.csv); real-data subsets: shapefit3.py N1 N2 ... -> fits3_test.csv
# more sphere simulations where bins are sparse, so that every bin has >= 499 null fits (FAP <= 0.002 reachable everywhere)
python3 final_catalog3.py        # first pass, for rho_med and n (warns about the sparse bins)
SP=$(python3 -c "import pandas as pd;C=pd.read_csv('catalog3.csv');print(','.join(str(x) for x in C[(C.n<35)&(C.rho_med>=0.3)].number_mp))")
for s in $(seq 4 33); do PATCH=$SP python3 shapefit3.py null $s; done
BIG=$(python3 -c "import pandas as pd;C=pd.read_csv('catalog3.csv');print(','.join(map(str,C[C.rho_med>=0.35].number_mp)))")
SPARSE=$(python3 -c "import pandas as pd;C=pd.read_csv('catalog3.csv');print(','.join(map(str,C[(C.rho_med>=0.35)&(C.n<35)].number_mp)))")
for s in 34 35 36; do PATCH=$BIG python3 shapefit3.py null $s; done
for s in $(seq 37 48); do PATCH=$SPARSE python3 shapefit3.py null $s; done
python3 patch_merge.py           # merges *_patch.csv into the base files
python3 final_catalog3.py        # significance, comparisons, flags, calibrated errors -> catalog3.csv
python3 sensescan.py             # period / sense-of-rotation scan for shape_ok objects -> sensescan.csv
python3 final_catalog3.py        # again, to merge the scan (dchi2_opp_scan)
python3 permnull.py              # shuffled-residual null test -> permnull.csv
python3 sim_ls_ellipsoid.py      # check of the support-function approximation for an LS ellipsoid
python3 stats3.py                # numbers quoted in the paper -> stats3.txt
python3 stats4.py                # systematics regressions, significance robustness, sense check -> stats4.json
python3 make_tables.py           # -> paper/tab_*.tex, gaia_dr4_angular_size_shapes.csv
python3 make_figures3.py         # -> paper/figures/*.pdf, fig_fits_ranges.csv (read by fill_paper.py)
python3 fill_paper.py            # paper/main_template.tex (text with @@placeholders@@) -> paper/main.tex
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex main
