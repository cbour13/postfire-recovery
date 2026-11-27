# Specification: in-sample check of the risk maps

**Written on Nov 26, 2026, from 22:40 until the commit that adds this file. That was after the study's results, the external test, the freeze and the risk-map pilot had all been seen. Committed before any of this check is coded, tested or run.**

This check is new work, added after the results. It changes no result. The registered definitions, the frozen model, `docs/findings.md`, `docs/model_card.md` and every dated log stay as they are. No frozen file changes: `calibration/frozen/`, `data/frozen/`, the files the freeze manifest lists, and the frozen pipeline.

New files only:
- `analysis/in_sample_check.py`;
- its tests, `tests/test_in_sample_check.py`, written first with hand-worked answers;
- its results, in `data/exports/risk_maps/` (git-ignored).

## Question

On the risk maps, a training fire's predictions are in-sample: the frozen logistic was fitted on that fire's labeled points. How different is the frozen fit's risk at a training fire's points from the risk given by a model that never saw that fire?

## Method (Christian, Nov 26)

- **Frozen risk.** `model/final_fit.risk` with `data/frozen/model/final_fit.joblib`, at every kept burned point of the 36 training fires: the 29,648 rows of `mart_point_recovery` in the main warehouse.
- **Held-out risk.** The logistic on set A refitted with the frozen fit's own code (`model/final_fit.fit_final`) and its own labels, weights and cutoffs. Christian chose this over the validation's stored held-out fits, which re-chose the label cutoffs in each fold (forest 0.46 to 0.63, shrubland -0.03 to 0.38, against the frozen 0.61 and 0.15).
  - The labels and weights are the full-data label step, exactly as `final_fit.main` builds them: `LabelEngine.full()`, slow below the chosen cutoffs, weights `train_weight`.
  - Each fit uses the labeled points of every fire outside one cross-validation fold, with weights rescaled to mean 1 on those points. It predicts every kept burned point of that fold's fires, labeled or not.
  - What this isolates: the fire's points are left out of the coefficients only. The fire still shaped the labels slightly, through the pooled recovery bars, the censoring model and the cutoff choice.
- **Folds.** The existing assignment, `data/results_v2/model/model_folds.csv`: 5 repeats (seeds 42 to 46) of 6 folds of the inference clusters. **All five repeats are used, each on its own** (Christian): 30 fits, so each fire gets five held-out risks per point, one per repeat.
- **Gates before any comparison** (each stops the run):
  - the full-data cutoffs equal the frozen recipe's (forest 0.61, shrubland 0.15);
  - the refit on all 36 fires reproduces the frozen fit's risk at all 29,648 points within 1e-12;
  - the fold table equals the test fires of the validation's saved packs;
  - every fire is held out in exactly one fold of each repeat.
- **Comparison**, per fire and repeat, at the fire's kept burned points:
  - the largest and the median absolute difference in risk, frozen minus held-out;
  - the rank correlation within the fire: Spearman, unweighted, with tied values given their average rank;
  - the top-20% overlap. **By area weight** (Christian): rank the fire's points by risk, highest first, and take points until 20% of the fire's area weight (`area_weight`, the hectares each point stands for) is used. Points with equal risk form one group. Only points wholly inside the 20% count; the point or group crossing the line is out. This is the rule of `top20_in_fire` in the Tableau export, with area weight in place of label weight. The overlap is the area weight of the frozen top set also in the held-out top set, divided by the area weight of the frozen top set.

## Reading rule (Christian, Nov 26; set before the result)

"Essentially unchanged" if every fire has rank correlation at least 0.99 and top-20% overlap at least 95%. With five repeats, this must hold for every fire in every repeat. Otherwise the report names the fires that fall short, and by how much.

This rule is not changed after the result is seen.

## Outputs, in `data/exports/risk_maps/`

- **`in_sample_check_by_repeat.csv`.** One row per fire and repeat (180 rows). Columns: fire, repeat, fold, point count, largest and median absolute difference, Spearman correlation, top-20% overlap, and the frozen and held-out top sets' area weights.
- **`in_sample_check.csv`.** One row per fire. For each measure, its worst value over the five repeats and its median over them.
- **`in_sample_check.md`.** The verdict under the reading rule, the shortfalls, the gates' results and a pointer to this specification.

The README of `data/exports/risk_maps/` gets one line pointing to them, marked as new work after the results.
