# Fu carbohydrate-sensitivity score and HbA1c in HPP

This experiment adapts the observational Guangzhou-cohort analysis from [Fu et al.](https://doi.org/10.1016/j.ebiom.2024.105483) to HPP. It uses the [existing seven-species mapping](../diet_carb_external_score_20261112_v1/README.md) and the 10k baseline discovery roster. The carbohydrate-to-fat energy ratio is computed from at least five eligible diary days in the first 14 days. Measured HbA1c is linked by participant, cohort and the nearest test date within 90 days of the midpoint of eligible diary dates.

The primary analysis compares the HbA1c slopes per standard deviation of the seven-species score above and below the analysis sample's median carbohydrate-to-fat ratio. Covariate effects are allowed to differ by group. Inference clusters by HPP family. The experiment also checks a continuous log-ratio interaction, exclusion of E. coli, diary coverage, HbA1c timing, and recorded stool handoff timing.

Run in the existing Pheno Python environment with NumPy, pandas, PyArrow and SciPy.

```bash
python -B fu_hba1c.py --self-check
python -B fu_hba1c.py \
  --project-root "$hpp_project_root" \
  --data-root "$hpp_data_root" \
  --output "$hpp_results_dir/fu_hba1c_aggregate.json"
```

The result JSON contains aggregate cohort counts, coefficient estimates and confidence intervals. The script reads HPP data inside TRE. The project root must expose the existing `analysis/shared` and `collaborator_handoff_20261102_v1/inputs/discovery_v2` releases.

The code uses the same models and input definitions as the verified TRE run on 2026-12-05. The command-line paths and the bundled covariate and inference helpers support running it from a checkout.
