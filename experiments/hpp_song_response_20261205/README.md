# Fiber-associated glucose responses in HPP

This experiment applies the response-prediction design of [Song et al.](https://www.nature.com/articles/s41467-025-66498-x) to observational HPP records. It checks coverage for HbA1c change after a recorded increase in fiber density and for short-term CGM differences across matched days. CGM day pairs compare higher and lower fiber days within the same person at similar recorded energy and carbohydrate share. The strictly time-ordered sensitivity uses CGM days after the recorded stool handoff.

The host model uses baseline HbA1c, BMI, age and sex. The expanded model adds Shannon diversity and up to ten gut abundance principal components. Both use the same held-out households. Transformations and hyperparameter selection use only training households. The verification script reruns the comparison, checks the saved results and recomputes AUC within each held-out fold.

Run inside TRE with NumPy, pandas, PyArrow, SciPy and scikit-learn installed. Keep the two experiment directories together in the checkout. The input reader imports helpers from the sibling [Fu HbA1c experiment](../fu_carb_hba1c_20261205/README.md). The HPP project root must point to the existing `analysis/shared` and `collaborator_handoff_20261102_v1/inputs` releases. Set the output to a writable TRE results directory.

```bash
python -B evaluate_response.py \
  --project-root "$hpp_project_root" \
  --data-root "$hpp_data_root" \
  --output "$hpp_results_dir/hpp_song_aggregate.json"

python -B verify_response.py \
  --project-root "$hpp_project_root" \
  --data-root "$hpp_data_root" \
  --results "$hpp_results_dir/hpp_song_aggregate.json"
```

The command-line version uses the definitions and models from the verified Pheno run on 2026-12-05. The scripts read participant data inside TRE and write aggregate results only.
