# The first draw of the external test fires: superseded

**Do not use these files as the fire list.**

These five files are the external test's first draw, kept byte for byte as committed in `07e017b`:
- `external_candidates.csv`
- `external_order.csv`
- `external_fires.csv`
- `external_clusters.csv`
- `external_draw.json`

**How they were drawn.** They follow `docs/external_test_spec.md` as it stood before amendment 1, which applied the written screens to both eras.

**Why they were superseded.** I decided amendment 1 (commit `cf2c412`) after this draw was seen and before any fire was extracted. It draws each era's test fires by the rules that era's training fires were actually chosen by:
- older fires by the written screens;
- recent fires by the recipe that chose the recent training fires in my original project plan (kept outside the repository; an earlier version of it is in the repository's history, commit 86041a6 (`docs/plan.md`, lines 92, 118 and 144)).

**What replaced them.** The redraw (`extract/external_redraw.py`) writes the current files under the same names in `extract/`. It reuses this draw's pool and measurements from `external_candidates.csv` here; nothing was re-measured.
