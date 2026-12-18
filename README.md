# Longitudinal MrVI (LMrVI): separating patient, time and patient-specific change in single-cell data

BMCS 4480 final project, Fall 2026.

Public repository: https://github.com/CharlotteZZh/LMrVI_Group_Proj

Final report: [`FinalProjectReport.pdf`](FinalProjectReport.pdf)

MrVI (Boyeau et al., *Nature Methods* 2025) learns how each cell would look in every sample, but it treats
each donor-by-visit sample as one unordered label. Our project asks, for every cell, how much of that
sample-to-sample variation comes from **who the patient is**, from **when the sample was taken** (shared
across patients), and from **patient-specific change over time**. We compare four approaches:

| Method | What it is | Code |
|---|---|---|
| **MrVI** + post-hoc split | Vanilla MrVI; each cell's counterfactual representations are regressed on donor + day (Type II sums of squares) | `mrvi_analysis.py` (Aim 1) |
| **LMrVI** | MrVI extended with three additive latent effects: patient `a`, shared time `b`, patient-by-time `c` (with a penalty λ on `c`) | `2_lmrvi/` (Aim 2) |
| **LMrVI c = 0** | Ablation of LMrVI without the patient-specific term | `2_lmrvi/` |
| **Pseudobulk LMM** | Per-cell-type pseudobulk with a random-intercept mixed model (non-deep baseline) | `3_evaluation/` (Aim 3) |

All four are scored on (1) a synthetic benchmark with planted patient, time and patient-specific
effects plus a null dataset, (2) held-out test samples (predicting expression at an unseen visit), and
(3) agreement on the real data. LMrVI was also extended to continuous time and tested on held-out
interior visits.

---

## 1. Repository layout

```
1_data_and_mrvi/             Step 1: data and vanilla MrVI (Aim 1)
  prepare_data.py              builds every dataset (main, pilot, synthetic, null) + QC tables
  mrvi_analysis.py             vanilla MrVI training, per-cell split, UMAP maps, DE
2_lmrvi/                     Step 2: the LMrVI model and its experiments (Aim 2)
  lmrvi/                       the LMrVI Python package (model, training, scoring)
  scripts/                     command-line experiments (benchmarks, final runs, time models, plate diagram)
  vanilla_mrvi_walkthrough.ipynb   walkthrough: vanilla MrVI on the pilot data
  lmrvi_walkthrough.ipynb          walkthrough: building and fitting LMrVI on the pilot data
3_evaluation/                Step 3: evaluation of all four methods (Aim 3)
  code/                        evaluation scripts and unit tests
  figures/                     evaluation figures
  tables/                      evaluation tables (benchmark AUROC, held-out scores, real-data agreement)
results/                     outputs of steps 1 and 2 (inputs to step 3)
  tables/                      MrVI and LMrVI tables; lmrvi_time_holdout/ = continuous-time experiments
  figures/                     MrVI and LMrVI figures, LMrVI plate diagram
requirements.txt             pinned Python dependencies
data/                        not on GitHub (files too large); see Section 2
```

## 2. Input data

All data come from one public dataset:

- **File:** `challenge_pbmc_cellxgene_230223.h5ad`
- **Source:** Lindeboom R.G.H. *et al.* (2024). Human SARS-CoV-2 challenge uncovers local and systemic
  response dynamics. *Nature* 631, 189–198. PBMC data from the COVID-19 Cell Atlas / Human Cell Atlas
  Data Portal (CELLxGENE format).
- **Content used:** 16 donors, 6 visits (D-1, D3, D7, D10, D14, D28; some visits missing) = 77
  donor-by-visit samples; ambient-corrected counts (rounded to integers; raw counts are
  controlled-access), RNA features only.

Download the file and place it in `data/`. Every other dataset is derived from it by `prepare_data.py`:

| File | Made by | Description |
|---|---|---|
| `data/main.h5ad` | `prepare_data.py main` | Real data: ~50,000 cells (subsampled evenly per sample), 2,000 HVGs chosen on training samples only, `split` = train / val / test per sample |
| `data/pilot.h5ad` | `prepare_data.py pilot` | ~5,000 cells, 4 donors × 6 visits, for quick tests |
| `data/synth.h5ad` | `prepare_data.py synth` | Synthetic benchmark: baseline cells shuffled to 12 fake donors × 3 visits, with planted patient (NK), time (B naive) and patient-specific (CD14+ inflammatory monocyte) effects, log2FC = 1 |
| `data/synth_half.h5ad` | `prepare_data.py synth` | Same, all effects halved (log2FC = 0.5) |
| `data/null.h5ad` | `prepare_data.py synth` | Same shuffle, nothing planted |

The full description of each step (and the obs columns) is in the docstring at the top of `prepare_data.py`.

## 3. System requirements and installation

- Python **3.10** (tested with 3.10.7), macOS or Linux. **CPU only**; no GPU is needed.
- Memory: everything runs on an **8 GB** laptop (the raw file is read in backed mode; MrVI DE uses
  `mc_samples = 20` for this reason).
- Disk: ~3 GB for the raw file plus ~1 GB for derived data; model fits take several GB more
  (kept locally, not on GitHub).

```bash
python3.10 -m venv lmrvi-env
source lmrvi-env/bin/activate
pip install -r requirements.txt
```

Key versions: scvi-tools 1.3.3 (provides MrVI), jax 0.6.2, anndata 0.11.4, scanpy 1.11.5, numpy 2.2.6.
Nothing needs compiling.

## 4. Quick test run

From the project root folder, with `lmrvi-env` active and the raw file in `data/`:

```bash
python 1_data_and_mrvi/prepare_data.py main                        # raw file -> data/main.h5ad
python 1_data_and_mrvi/prepare_data.py pilot                       # -> data/pilot.h5ad
python 1_data_and_mrvi/mrvi_analysis.py train pilot --max-epochs 5 # MrVI on the pilot data
python 1_data_and_mrvi/mrvi_analysis.py split pilot                # per-cell split -> results/tables/split_pilot.csv
python -m unittest discover -s 3_evaluation/code -p "test_*.py"   # evaluation unit tests (17 tests, no data needed)
```

`2_lmrvi/lmrvi_walkthrough.ipynb` fits LMrVI on the pilot data step by step (open it from `2_lmrvi/`
with `2_lmrvi/pilot.h5ad` linked as in Section 5.2).

## 5. Reproducing the results in the report

Run all commands from the project root folder with `lmrvi-env` active.

### 5.1 Data and vanilla MrVI (Aim 1)

```bash
python 1_data_and_mrvi/prepare_data.py all          # main, pilot, synth (+ synth_half, null), qc
python 1_data_and_mrvi/mrvi_analysis.py all main    # train, split, maps, de on the real data
python 1_data_and_mrvi/mrvi_analysis.py train synth && python 1_data_and_mrvi/mrvi_analysis.py split synth
python 1_data_and_mrvi/mrvi_analysis.py train null  && python 1_data_and_mrvi/mrvi_analysis.py split null
```

`mrvi_analysis.py <step> <data>`, where `<data>` is `main`, `pilot`, `synth`, `synth_half` or `null`:

| Step | What it does | Output |
|---|---|---|
| `train` | MrVI with sample = donor × day, batch = pool, raw counts; up to 100 epochs (`--max-epochs N` to change), batch size 256, 90/10 train/validation split, early stopping after 15 epochs without improvement | `results/models/<data>/` (local only) |
| `split` | For each cell, regress its counterfactual representations over admissible samples on donor + day (Type II SS) → `var_patient`, `var_time`, `var_specific` and their shares | `results/tables/split_<data>.csv` |
| `maps` | UMAP of MrVI's sample-free representation `u`, coloured by the shares; mean shares per cell type | `umap_<data>.csv`, `celltype_summary_<data>.csv`, `umap_shares_<data>.png`, `celltype_shares_<data>.png` |
| `de` | MrVI multivariate DE (covariates donor + day) on the top time-affected cells | `de_genes_<data>.csv`, `de_top_genes_<data>.png` |
| `all` | train, split, maps, de | |

`prepare_data.py qc` writes `results/tables/qc_pool_summary.csv` (cells, donors, days per 10x pool,
checks visit is not confounded with batch) and `qc_sample_sizes.csv` (cells per donor × day).

### 5.2 LMrVI (Aim 2)

The LMrVI package is in `2_lmrvi/lmrvi/` (`model.py` user-facing `LMrVI` class, `_module.py`
network, `data.py` data preparation, `experiments.py` fitting, `analysis.py` per-cell decomposition
into `var_patient` / `var_time` / `var_specific`, `recovery.py` synthetic-benchmark scoring,
`validation.py` held-out prediction scoring).

The development scripts read the `.h5ad` files from `2_lmrvi/`, so link them once:

```bash
for f in main pilot synth synth_half null; do ln -sf ../data/$f.h5ad 2_lmrvi/$f.h5ad; done
```

**How visits are used.** The shared visit effect `b` is fixed at 0 at the baseline visit (`D-1` for real
data, `V1` for synthetic data). Visit labels are converted to numbers (`D-1` → −1, `D3` → 3, …, `D28` → 28;
synthetic visits use the numeric `day_num` column, 1–3), so visits are ordered by time, not alphabetically,
and elapsed days are counted from baseline. The final model uses visit order through a **temporal
smoothness penalty** (`temporal_penalty = 1`): the shared visit effect `b` must change gradually between
consecutive visits, measured per elapsed day. The other order-aware options are the random-walk penalty on
each donor's `c` (`walk_penalty`) and the continuous-time modes (`time_mode = "linear"` or `"interpolate"`).

**Final LMrVI (used in the report):** λ = 1, temporal smoothness 1, 25 epochs, batch size 512, averaged over
seeds 0-2. Run in this order:

```bash
python 2_lmrvi/scripts/run_lmrvi_improved.py       # synthetic + null: λ = 0.1 vs 1, original vs centered scoring
python 2_lmrvi/scripts/run_lmrvi_ordered.py        # synthetic + null: with vs without visit order (selects the final model)
python 2_lmrvi/scripts/run_lmrvi_improved_main.py  # final model on real data, 3 seeds, held-out test predictions
```

These need the vanilla MrVI models from 5.1 (they reuse its admissibility mask) and write:

| File (in `results/`) | Content |
|---|---|
| `tables/lmrvi_improvement_metrics.csv` | Benchmark AUROC / false-positive rates for MrVI, LMrVI λ = 0.1, λ = 1 and c = 0 (no visit order), original vs centered scoring, per seed and 3-seed ensemble |
| `tables/lmrvi_ordered_metrics.csv` | Same benchmark for λ = 1 without visit order (`discrete`), with a random walk on `c` (`walk10`), with temporal smoothness of `b` (`smooth1`, selected), both (`walk10_smooth1`), and the c = 0 ablation of `smooth1` |
| `tables/lmrvi_split_{main,synth,null}.csv` | Final LMrVI per-cell split (same columns as MrVI's `split_*.csv`) |
| `tables/lmrvi_c0_split_{synth,null}.csv` | c = 0 ablation of the final model |
| `tables/lmrvi_test_predictions.csv.gz` | Predicted expression for the 4 held-out test samples |
| `tables/lmrvi_celltype_summary_main.csv`, `figures/lmrvi_umap_shares_main.png`, `figures/lmrvi_celltype_shares_main.png` | Real-data summaries on MrVI's UMAP layout |

Scoring ("centered"): LMrVI's `c` counterfactuals are split ANOVA-style into donor, day and interaction
parts; the donor part counts as patient, the day part as time, and only the interaction as
patient-specific change (details in the docstring of `run_lmrvi_improved.py`).

**Plate diagram** of LMrVI's generative and inference process (no data needed):
`python 2_lmrvi/scripts/plot_plate_diagram.py` → `results/figures/lmrvi_plate_diagram.png` and `.pdf`.

**Development runs (λ selection and earlier λ = 0.1 results, documented for completeness):**

| Script | Purpose |
|---|---|
| `run_lmrvi_validation.py` | Fit on training samples; choose λ (`--lambdas`, default 0.1 1 10) on validation visits |
| `run_lmrvi_lambda_validation.py` | Finer comparison of λ = 0.1, 0.3, 1 over 2 seeds |
| `run_lmrvi_recovery.py` | Synthetic + null recovery at 25 and 50 epochs |
| `run_lmrvi_lambda_recovery.py` | Recovery for λ = 0.1, 0.3, 1 and seeds 0, 1 |
| `run_lmrvi_final_benchmarks.py`, `run_lmrvi_final_main.py`, `run_lmrvi_final_predictions.py`, `plot_lmrvi_final_umap.py`, `package_lmrvi_final_handoff.py` | Earlier λ = 0.1 final pipeline (superseded by the λ = 1 runs above; `run_lmrvi_improved_main.py` reuses its prediction functions) |

Common options: `--epochs` (25), `--batch-size` (512), `--seed` (0), `--specific-penalty` λ (1.0),
`--min-cells` (5, minimum cells per donor × cell type to score), `--output` (folder under `2_lmrvi/outputs/`).

**Continuous-time LMrVI (held-out interior visits):** each run hides one visit (D3, D7, D10 or D14) for
every donor, predicts it, and compares with two references: `no_change` (the donor's baseline) and
`interpolate` (time-weighted mix of the donor's neighbouring visits).

```bash
S=2_lmrvi/scripts; O=2_lmrvi/outputs/time_compare
python $S/compare_time_holdout.py --time-mode linear      --tag linear        --output $O
python $S/compare_time_holdout.py --time-mode interpolate --tag interp        --anchor --blend-specific --output $O
python $S/compare_time_holdout.py --time-mode interpolate --tag interp_smooth --temporal-penalty 1 --output $O
python $S/compare_time_holdout.py --time-mode interpolate --tag walk100       --walk-penalty 100 --days D7 D14 --anchor --blend-specific --output $O
python $S/run_lmrvi_time_holdout.py --holdout-day D14     # single-visit holdout
```

| Option | Meaning |
|---|---|
| `--time-mode` | `linear`: time effect scales with elapsed days; `interpolate`: blend neighbouring visits' effects by elapsed time |
| `--temporal-penalty` | Smoothness penalty on the time effect across visits |
| `--walk-penalty` | Random-walk penalty on each patient's `c` across consecutive visits |
| `--anchor` | Also score predictions starting from the donor's neighbouring visit instead of baseline (`model_anchor`) |
| `--blend-specific` | Also score predictions that use the donor's own `c` from neighbouring visits (`model_blend`) |
| `--days` | Visits to hold out (default D3 D7 D10 D14) |

Outputs (copied to `results/tables/lmrvi_time_holdout/`): `compare_<tag>_seed0.csv`, one row per held-out
day × donor × cell type × method with `level_pearson`, `level_mae`, `change_pearson`; and
`holdout_D14_cell_types.csv` / `holdout_D14_donors.csv` from `run_lmrvi_time_holdout.py`.

### 5.3 Evaluation of all four methods (Aim 3)

Needs `data/*.h5ad` and the MrVI and LMrVI tables in `results/tables/` (Sections 5.1-5.2).

```bash
python 3_evaluation/code/run_analysis.py --data data --project .     # ~2 min
```

`run_analysis.py` copies the MrVI and LMrVI tables into `3_evaluation/` (`inputs_A/`, `inputs_B/`), records their
SHA-256 checksums in `3_evaluation/tables/run_inputs.json`, then runs:

| Script | What it does |
|---|---|
| `evaluate.py --data --results --out --normalization` | Pseudobulk per sample × cell type (`--normalization cell_mean` (default) or `pooled_counts`), random-intercept mixed model (Pseudobulk LMM), and the synthetic benchmark for MrVI (AUROC per planted effect, 300 bootstrap resamples, seed 4480; null false-positive rates) |
| `complete_c.py --data --a --b` (MrVI and LMrVI table folders) | Same benchmark for all four methods, paired LMrVI-vs-other differences, real-data per-cell and per-cell-type agreement of MrVI and LMrVI, figures |
| `score_heldout.py --data --predictions` | Scores held-out test-sample predictions (expression level and change from baseline) for all methods |
| `test_*.py` | Unit tests: `python -m unittest discover -s 3_evaluation/code -p "test_*.py"` |

Outputs: tables in `3_evaluation/tables/` (listed below) and figures in `3_evaluation/figures/`.

| Table (in `3_evaluation/tables/`) | Content |
|---|---|
| `benchmark_common_coverage.csv` | Main synthetic benchmark: AUROC (95% bootstrap CI) and false-positive rates per method × effect, on cells scored by every method (`figures/benchmark_four_methods.png`) |
| `benchmark_all_available.csv`, `benchmark_available.csv`, `benchmark_sample_count_matched.csv`, `benchmark_label_coverage.csv` | Sensitivity versions (all scored cells, matched admissible-sample counts) and label coverage |
| `benchmark_half_strength.csv` | Pseudobulk LMM benchmark on `synth_half` (effects halved) |
| `paired_method_differences.csv` | LMrVI minus each other method, paired bootstrap |
| `mixed_split_{main,synth,synth_half,null}.csv`, `mixed_variance_summary.csv` | Pseudobulk LMM per-cell split and variance components |
| `heldout_four_method_summary.csv`, `heldout_four_method_by_donor.csv`, `heldout_four_method_scores.csv` | Held-out test-sample prediction (nearest visit, same-day mean, Pseudobulk LMM, LMrVI): Pearson r of level and change from D-1 |
| `heldout_scores_by_donor.csv`, `heldout_scores_by_sample_celltype.csv`, `heldout_coverage.csv` | Held-out scores by donor / cell type and coverage |
| `real_percell_agreement.csv`, `real_group_summary.csv`, `real_state_contrasts.csv`, `mrvi_real_*.csv` | Real data: MrVI-vs-LMrVI agreement per cell, per cell type and per cell state |
| `run_inputs.json`, `input_sha256.json`, `b_input_sha256.json`, `software_versions.json`, `data_audit.json`, `fit_leakage_audit.csv`, `completion_status.json` | Provenance: input checksums, versions, audits |

Larger intermediates (pseudobulk matrices, per-cell copies, prediction vectors) are regenerated by the
same command and are not on GitHub.

*Note:* `run_analysis.py` originally ended with a `write_summary.py` step that was never added to the
repository; that step was removed (all tables and figures are produced before it). Its checksum helper
was also made compatible with Python 3.10.

## 6. Output files

| Folder | Files |
|---|---|
| `results/tables/` | `qc_*.csv` (QC), `split_*.csv` / `umap_main.csv` / `celltype_summary_main.csv` / `de_genes_main.csv` (MrVI), `lmrvi_*` (LMrVI), `lmrvi_time_holdout/` (continuous time) |
| `results/figures/` | `umap_shares_main.png`, `celltype_shares_main.png`, `de_top_genes_main.png` (MrVI); `lmrvi_umap_shares_main.png`, `lmrvi_celltype_shares_main.png` (LMrVI); `lmrvi_plate_diagram.png/.pdf` (LMrVI plate diagram) |
| `3_evaluation/tables/` | Evaluation tables (Section 5.3) |
| `3_evaluation/figures/` | `benchmark_four_methods.png` (synthetic AUROC), `heldout.png`, `heldout_four_methods.png` (held-out prediction), `real_shared_umap.png`, `real_celltype_comparison.png`, `real_percell_density.png`, `mixed_real_shares.png` (real data) |

Not on GitHub because of size (regenerated by the commands above): `data/`, MrVI checkpoints in
`results/models/`, and LMrVI fits in `2_lmrvi/outputs/`.

## 7. Response to presentation feedback

**Plate diagram / new generative and inference process.** `results/figures/lmrvi_plate_diagram.png`
(and `.pdf`, made by `2_lmrvi/scripts/plot_plate_diagram.py`) shows the LMrVI generative process
(panel A) and amortized inference (panel B). The donor, shared-visit and donor-by-visit terms that
LMrVI adds to MrVI are highlighted in orange, and the training objective, including the
time-smoothness penalty, is written under the diagram. It is Figure 4 of the report, and Section 2.3
of the report gives the model equations.

**Where the continuous time input is useful.** Visits are unevenly spaced (D-1, D3, D7, D10, D14,
D28), and elapsed days are used in three ways: (1) the smoothness penalty on the shared visit effect
divides each change by the number of days between visits, which gave the best patient-specific
detection among the visit-order variants (`results/tables/lmrvi_ordered_metrics.csv`); (2)
interpolated time predicts a visit that was never observed from its neighbours, which fitted the
response much better than a linear trend but did not clearly beat direct interpolation between a
donor's neighbouring visits (`results/tables/lmrvi_time_holdout/`); (3) donors sampled on different
schedules can share one time axis. Continuous time does not support forecasting beyond the last
observed visit. See "Where continuous time is useful" in Section 5.1 of the report.

## References

- Boyeau P. *et al.* (2025). Deep generative modeling of sample-level heterogeneity in single-cell
  genomics. *Nature Methods*. doi:10.1038/s41592-025-02808-x
- Lindeboom R.G.H. *et al.* (2024). Human SARS-CoV-2 challenge uncovers local and systemic response
  dynamics. *Nature* 631, 189–198.
- Gayoso A. *et al.* (2022). A Python library for probabilistic analysis of single-cell omics data.
  *Nature Biotechnology* 40, 163–166 (scvi-tools).
