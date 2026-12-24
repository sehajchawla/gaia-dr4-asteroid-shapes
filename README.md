# Asteroid sizes, shapes and spin axes from Gaia DR4 angular sizes

[![arXiv](https://img.shields.io/badge/arXiv-2612.37966-b31b1b.svg)](https://arxiv.org/abs/2612.37966)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25394753.svg)](https://doi.org/10.5281/zenodo.25394753)

Paper: [arXiv:2612.37966](https://arxiv.org/abs/2612.37966) (astro-ph.EP).
Archived on Zenodo: [doi:10.5281/zenodo.25394753](https://doi.org/10.5281/zenodo.25394753) (all versions).

Author: Sehaj Hitesh Chawla (Independent Researcher, Chicago, IL, USA; ORCID [0009-0009-6806-8566](https://orcid.org/0009-0009-6806-8566)).

This repository holds the paper, code and data products for *Sizes, shapes and spin axes of asteroids from the image-profile angular sizes in Gaia Data Release 4*.

For every transit of a solar-system object, Gaia DR4 gives an `angular_size`: the radius of a Lommel–Seeliger sphere fitted to the along-scan image profile. We convert these radii to kilometers using the observer distance implied by the reduced magnitudes, check them against planetary satellites and VLT/SPHERE asteroids (extending the validation in the DR4 documentation, Sect. 12.4.1.2), and fit a rotating triaxial ellipsoid with a free spin axis to each asteroid's series of along-scan widths.

## Main results

The four large Uranian satellites come out within about 2% of their Voyager radii. When every transit is used, the median asteroid sizes are unbiased down to an apparent radius of about 0.25 along-scan pixel (15 mas); keeping only the high signal-to-noise transits inflates the sizes of small, faint targets by tens of percent. The ratio to thermal-infrared diameters varies with albedo and apparent brightness, however: dark asteroids come out 3–10% smaller, bright ones 16–24% larger at 0.2–0.3 pixel and 3–6% larger above 0.4 pixel. Albedo and apparent magnitude are strongly correlated at a given apparent size, and with an albedo independent of the diameter most of the trend follows magnitude. Its cause (the Lommel–Seeliger template, the point-spread function, brightness-dependent effects in the image processing, or errors of the thermal diameters) is open.

For the 42 SPHERE asteroids, the ellipsoid volume-equivalent diameters have a median ratio of 0.998 and an rms scatter of 4.4% (for the 33 that have NEOWISE diameters, 4.6% against 8.0% for NEOWISE), and the axis ratio c/a correlates with SPHERE at r = 0.90. Simulated spheres with each object's own sampling and noise show that 117 of the 1,301 fitted asteroids are significantly non-spherical (false-alarm probability ≤ 0.002; 2.2 false detections expected). For the 91 of these that are well resolved and have usable sizes, the spin axes lie a median of 9° from published poles (7° from adaptive-optics and spacecraft poles). The sense of rotation is much weaker: after a scan of the rotation period it is determined (`dchi2_opp_scan` ≥ 15) for only 31 of the 91.

## Contents

| Path | What it is |
|---|---|
| `paper/main.tex`, `paper/main.pdf` | Manuscript (AASTeX 6.31), figures and tables |
| `gaia_dr4_angular_size_shapes.csv` | **Released catalog**: 1,301 asteroids (columns below) |
| `catalog3.csv` | Full internal catalog, including the thermal and SPHERE merge columns |
| `fits3.csv` | Raw ellipsoid fits |
| `null3_*.csv`, `inj3_*.csv`, `fits3_smear.csv`, `sensescan.csv`, `permnull.csv` | Sphere simulations (3 to 48 per object, so that every bin has at least 499), injected-ellipsoid tests, the smear robustness refit and the period/sense scan |
| `transits_with_radius.csv` | Per-transit data: geometry, Δ, radius in km, along-scan smear (60,088 transits) |
| `obs/`, `lit/` | Raw Gaia TAP downloads and literature catalogs (SPHERE, NEOWISE, AKARI, Ďurech & Hanuš 2023, LCDB of October 2023) |
| `resolved_objects.csv`, `spins_full.csv`, `dr4_binary_cands.csv` | DR4 object list, DR4 photometric spin solutions (with `phot_inversion_flags`) and DR4 astrometric binary candidates (from `get_data.py`) |
| `object_radii.csv`, `merged.csv`, `bias_bins.csv` | Median radii per object, the merge with SPHERE/NEOWISE/AKARI, and the binned ratios of Fig. 2 |
| `lcdb_sidereal.csv` | LCDB sidereal periods and up to four poles per object (from `lcdb_periods.py`) |
| `stats3.txt`, `stats4.json`, `fig_fits_ranges.csv`, `paper/numbers.txt` | Numbers quoted in the paper |
| `paper/poleout_comments.tsv` | The hand-written comments of Table 4 |

## Code

`get_data.py` downloads every input; its outputs are already included (it does not overwrite the October 2023 LCDB file with a later release). `tap.py` and `fetch.py` are the archive query helpers it uses, `geom.py` holds the geometry functions, and `compare.py` merges the median sizes with SPHERE, NEOWISE and AKARI. `radii.py` reconstructs the distances and converts radii to km, `smear.py` estimates the along-scan smear, `lcdb_periods.py` extracts LCDB sidereal periods and poles, and `shapefit3.py` is the ellipsoid fitter, with modes for the real data (all objects, or a subset with `shapefit3.py N1 N2 ...` → `fits3_test.csv`), sphere simulations (`null SEED`), injections (`inject SEED`) and the smear test (`smear N1 N2 ...`). `patch_merge.py` merges partial reruns of the simulations (`*_patch.csv`) into the main files; with `--fits` it also merges a subset refit (`fits3_test.csv`) into `fits3.csv`. `sensescan.py` refits the shape sample over 81 periods within ±4 P²/T to test the sense of rotation, and `permnull.py` repeats the significance test with shuffled residuals instead of Gaussian noise. `sim_ls_ellipsoid.py` checks the forward model against a direct simulation of a Lommel–Seeliger ellipsoid. `final_catalog3.py`, `stats3.py`, `stats4.py`, `make_tables.py` and `make_figures3.py` build the catalog, the quoted numbers (`stats3.txt`, `stats4.json`, `fig_fits_ranges.csv`), the tables and the figures, and `fill_paper.py` writes `paper/main.tex` from `paper/main_template.tex`, inserting every number that describes the data (listed in `paper/numbers.txt`). `run_all.sh` runs everything in order; the fits and simulations take a few hours on 4 cores. The `at_bound` column of the raw fit files (`fits3.csv`, `null3_*.csv`, `inj3_1.csv`) uses an older rule; `final_catalog3.py` recomputes it, and the value in the catalogs is the one to use. Requirements: Python 3 with numpy, scipy, pandas, matplotlib and requests (the versions used are in `requirements.txt`), and a TeX installation with AASTeX for the paper.

## Catalog columns (`gaia_dr4_angular_size_shapes.csv`)

How to use it:
- Sizes: use `D_eq` with `e_Deq_cal` for objects with `size_ok`; check `albedo_warn`.
- Shapes and spin axes: use only objects with `shape_ok`.
- Sense of rotation: trust it only where `dchi2_opp_scan` ≥ 15.


- `number_mp`, `name`; `P_source` (LCDB or DR4), `P_h` (period used), `P_DR4`, `P_LCDB` (all in hours), `drift_rot` (accumulated phase difference between the two periods over the DR4 baseline, in rotations).
- `n` (transits used), `n5` (transits above 5σ), `rho_med` (median apparent radius, AL pixels), `snr_med` (median transit S/N), `r_helio` (median heliocentric distance, au).
- `a`, `b`, `c` (semi-axes, km), `e_a`, `ba`, `e_ba`, `cb`, `e_cb`, `ca`, `e_ca`.
- `D_eq`, `e_Deq` (formal; all diameters in km), `e_Deq_cal` (formal error, plus a 2.2% term calibrated on SPHERE, plus `s_rho`: 12% for rho_med < 0.35 px and 6% for 0.35–0.5 px, derived from the scatter against NEOWISE; use this one. It is symmetric, while part of the scatter is the albedo-dependent offset above), `D_sph` (diameter of the best-fitting sphere).
- `lam`, `bet`, `e_lam`, `e_bet`: ecliptic spin axis (deg), right-handed rotation. The sense of rotation is often not secure; see `dchi2_opp`.
- `chi2_ell`, `chi2_sph`, `dchi2` (sphere minus ellipsoid), `dchi2_opp` (best opposite-sense solution minus best, at the fixed period), `dchi2_opp_scan` (the same after scanning the period over ±4 P²/T; shape sample only; use this one, see the note below), `dchi2_mirror` (best solution near the mirror pole minus best; empty when the mirror is close to the best pole), `fap` (false-alarm probability from the sphere simulations in the object's bin of apparent size and number of transits), `sys_floor` (fitted fractional error floor).
- Note on `dchi2_opp_scan`: the sense of rotation is determined only where it is at least 15. Values below 15, including negative ones, mean that the sense is undetermined. A negative value means that the best solution of the scan has the opposite sense to the catalog axis; this is not significant, the reference poles mostly agree with the catalog sense in such cases (Sect. 5.4 of the paper), and the axis should not be flipped on this basis.
- Flags: `significant` (fap ≤ 0.002), `size_ok` (rho_med ≥ 0.25, snr_med ≥ 3, D_eq error before the `s_rho` term ≤ 20%, and b/a and c/b above their lower bounds: use only these for D_eq; for the others D_sph is a rougher estimate), `albedo_warn` (size_ok, rho_med < 0.4 and a thermal albedo ≥ 0.15: these sizes exceed the thermal diameters by 10–20% in the median, and which of the two is right is not known), `shape_ok` (significant, rho_med ≥ 0.35 and size_ok: use only these for shapes and spin axes).
- Comparisons: `sep_DR4`, `sep_DR4_mirror` (separation from the mirror pole λ+180°, β), `ba_DR4`, `sep_D23`, `sep_LCDB` (deg), `ref_LCDB_pole` and `class_LCDB_pole` (source of the LCDB reference pole; 0 = adaptive optics or spacecraft, 1 = other inversions, 2 = Gaia photometry, including Ďurech & Hanuš 2018 and Ďurech et al. 2019 based on Gaia DR2), `D_SPHERE`, `D_NEOWISE`, `pV_NEOWISE`, `D_AKARI`, `pV_AKARI`, `dr4_astrometric_binary_cand`.

## License

The code is released under the MIT License (see `LICENSE`). The catalog and the other data products derived in this work are released under the Creative Commons Attribution 4.0 International license (CC BY 4.0). The third-party inputs in `obs/` and `lit/` (Gaia DR4 from the ESA Gaia archive, VizieR catalogs, the LCDB) are included for reproducibility and remain subject to the terms of their providers.


## How to cite

Please cite the paper, and the Zenodo archive if you use the code or catalog:

```bibtex
@ARTICLE{Chawla2026,
       author = {{Chawla}, Sehaj Hitesh},
        title = "{Sizes, shapes and spin axes of asteroids from the image-profile angular sizes in Gaia Data Release 4}",
      journal = {arXiv e-prints},
         year = 2026,
        month = dec,
          eid = {arXiv:2612.37966},
archivePrefix = {arXiv},
       eprint = {2612.37966},
 primaryClass = {astro-ph.EP},
          doi = {10.48550/arXiv.2612.37966}
}

@SOFTWARE{Chawla2026code,
       author = {{Chawla}, Sehaj Hitesh},
        title = "{Code and catalog for: Sizes, shapes and spin axes of asteroids from the image-profile angular sizes in Gaia Data Release 4}",
    publisher = {Zenodo},
         year = 2026,
          doi = {10.5281/zenodo.25394753}
}
```

GitHub's "Cite this repository" button uses `CITATION.cff`.

## Data credits

Gaia DR4 (ESA/Gaia/DPAC), VizieR (CDS), the Asteroid Lightcurve Database (Warner et al. 2009) and NASA ADS. Please cite the original catalogs when you use the comparison columns.
