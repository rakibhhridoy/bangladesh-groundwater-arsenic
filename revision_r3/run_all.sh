#!/bin/bash
# Run every analysis of the second revision, in order, from the repository root.
set -e
cd "$(dirname "$0")/.."
OUT=revision_r3/output; mkdir -p $OUT
cp revision_r2/expected/r10_*.csv $OUT/          # digitised borehole logs
A=revision_r3/analysis
for s in s01_well_matching r01b_station_id r02_geology_vs_depth r03_depthwise_and_crossover \
         r04_saturation_indices r05_phosphate_method r06_gb_validation r07_crossover_sensitivity r08_boundary_distance \
         r11_borehole_logs s02_well_level s03_campaign_alluvial s04_clustered_regression \
         s05_repeated_cv s06_depthwise_ci s07_well_correlations s08_survey_replication r09_supp_tables; do
  echo "== $s"; python3 -W ignore $A/$s.py > /dev/null
done
