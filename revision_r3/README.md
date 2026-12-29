# Second-revision analyses (GSD-D-26-01044R1)

Scripts for the analyses added or recomputed in the second revision of
*Depositional Environment and Depth-Stratified Geochemical Association of Arsenic
and Phosphate in Bangladesh Groundwater* (Groundwater for Sustainable Development,
under review). Where a script or number differs from `revision_r2/` or `src/`, this
folder is the current version.

## Changes from `revision_r2/`

- **Wells sampled in both campaigns are matched more completely.** Fifteen wells have
  station identifiers written differently in the two campaigns. Matching them gives
  914 wells, 893 of them sampled in both campaigns. Every analysis that resamples or
  counts wells uses this key.
- **The DPHE/BGS survey comparison is recomputed** (`analysis/s08_survey_replication.py`)
  with values below detection treated consistently. It replaces
  `revision_r2/analysis/bgs_replication.py`.
- **Tied depths stay in the same class** when depth is divided into 17 bins (Table S11).

## Running

From the repository root:

```bash
bash revision_r3/run_all.sh          # all analyses, in order
```

Outputs go to `revision_r3/output/`. `expected/` holds the summary files from the
authors' run for checking a rerun. The PHREEQC, gradient-boosting and deposit-versus-depth
steps take several minutes each. The digitised borehole logs are read from
`revision_r2/expected/`; the digitising scripts are unchanged in `revision_r2/analysis/`.

## Scripts and what they reproduce

| Script | Manuscript / Supplement |
|---|---|
| `analysis/s01_well_matching.py` | Well key used by the other scripts; matched identifiers (Table S20) |
| `analysis/r01b_station_id.py` | Identifiers whose depth or coordinates disagree between campaigns (Table S17) |
| `analysis/r02_geology_vs_depth.py` | Deposit type against depth, shallow wells, depth-matched pairs, Mantel–Haenszel (Tables S7, S11) |
| `analysis/r03_depthwise_and_crossover.py` | Partial correlations by physiographic unit (Table S10) |
| `analysis/s06_depthwise_ci.py` | Depth-class correlations with whole-well bootstrap intervals (Table 4, Table S8) |
| `analysis/r04_saturation_indices.py` | PHREEQC saturation indices (Tables S12, S13) |
| `analysis/r05_phosphate_method.py` | Phosphate method checks and between-campaign repeatability |
| `analysis/r06_gb_validation.py` | Gradient boosting under grouped folds; SHAP by depth (Table S15) |
| `analysis/s05_repeated_cv.py` | Repeated cross-validation (Table S14) |
| `analysis/r07_crossover_sensitivity.py` | Settings grid for the withdrawn crossover depth (Table S9) |
| `analysis/r08_boundary_distance.py` | Distance to mapped unit boundaries (Table S16) |
| `analysis/r11_borehole_logs.py` | Deposit-type comparison on wells with borehole logs (Table S19) |
| `analysis/s02_well_level.py` | Results with each well counted once (Table S21); partial correlations controlling iron |
| `analysis/s03_campaign_alluvial.py` | Deposit-type contrast by campaign; alluvial group |
| `analysis/s04_clustered_regression.py` | Regression with standard errors clustered by well |
| `analysis/s07_well_correlations.py` | Correlations with each well counted once |
| `analysis/s08_survey_replication.py` | Comparison with the DPHE/BGS (2001) survey (Section 3.6, Table 5) |
| `analysis/r09_supp_tables.py` | Writes the supplementary tables as LaTeX from the outputs above |
| `figures/*.py` | Main, graphical-abstract and supplementary figures; run after the analyses |

## Inputs and requirements

The same as for [`revision_r2/`](../revision_r2/README.md), including
`revision_r2/inputs/`. Figures 4 to 6 also use `revision_r2/figures/lib/` and the
tables written by `src/h2_depth` and `src/h3_seasonal`.
