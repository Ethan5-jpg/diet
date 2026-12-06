# HPP fiber density and mean CGM

This experiment compares gut microbiome interaction models against the archived Method A no-interaction model (E1, fiber density, and D_Glu, person-level mean CGM glucose). The reference model already includes microbiome main effects. Every variant uses the same discovery participants and family-held-out scoring.

| Variant | Interaction correction added to the reference prediction |
| --- | --- |
| `gut_full` | Archived Method A gut-PC correction |
| `gut_half` | Half of the Method A correction |
| `panel_full` | Correction from three-species abundance and gut Shannon diversity with the linear and quadratic fiber terms |
| `panel_half` | Half of the panel correction |
| `blend_half` | Equal blend of the two corrections, contracted by half |
| `gut_calibrated` | Method A correction with a multiplier fit on an extra training-family calibration split |

The panel uses the [previous fixed species score](../../experiments/experiment2_Effect_Modification/v3/fermentation_score.py), based on *R. bromii*, *B. adolescentis* and *E. rectale* (including the *A. rectalis* alias). The script replays the archived family folds and checks the archived scores before evaluating two additional seeded family partitions. The point-estimate criterion is a gain of at least 0.10 R² percentage points and at least three positive folds in each partition. Simultaneous 95% intervals resample paired contributions by family across the three partitions, conditional on the fitted fold models. All partitions reuse the same discovery cohort.

Run inside Pheno with NumPy, pandas, SciPy, PyArrow and scikit-learn. Point `--project-root` to the read-only HPP release with the archived Method A v2 code and inputs. Set `--output` to a path in your own writable Pheno workspace. The script writes aggregate scores only.

```bash
python -B fiber_stability.py \
  --project-root "$hpp_input_project" \
  --output "$hpp_output_folder/fiber_stability_aggregate.json"
```
