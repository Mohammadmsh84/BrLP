# BrLP Phase 2 — extended longitudinal MRI evaluation

Independent reproduction-style evaluation of [Brain Latent Progression](https://github.com/LemuelPuglisi/BrLP), based on the supplied [arXiv v2 manuscript](https://arxiv.org/abs/2502.08560). This extends, but does not replace, the earlier three-subject pilot.

## Completed experiments

| Configuration | Test batches | Predictions | Unique participants |
|---|---|---:|---:|
| Single-image, locally fitted linear auxiliary model (LM) | A01 | 75 | 20 |
| Sequence-aware, pretrained disease course model (DCM) | A01, A02, B01, C01, C02, C03 | 312 | 120 |

There are 52 overlapping targets and 20 overlapping individuals: 387 predictions correspond to 335 unique target images and 120 unique individuals. The modes must **not** be pooled. C04 and C05 are present in the test archive inventory but not evaluated here; no completed single-image A02 results were supplied.

## Seven endpoints versus the published paper

All means ± sample SD; volume errors are expressed in percentage points of normalized volume, not percentage change or mL. Internal paper comparisons use the appropriate Table 2 row for each mode.

| Metric | LM A01 | Paper internal LM | DCM | Paper internal DCM |
|---|---:|---:|---:|---:|
| SSIM ↑ | 0.9122 ± 0.0185 | 0.914 ± 0.028 | 0.9136 ± 0.0197 | 0.914 ± 0.026 |
| MSE ↓ | 0.00461 ± 0.00151 | 0.004 ± 0.002 | 0.00474 ± 0.00178 | 0.004 ± 0.002 |
| Hippocampus ↓ | 0.02267 ± 0.02283 | 0.022 ± 0.021 | 0.02637 ± 0.02297 | 0.020 ± 0.017 |
| Amygdala ↓ | 0.01404 ± 0.01171 | 0.015 ± 0.013 | 0.01869 ± 0.01475 | 0.014 ± 0.012 |
| Lateral ventricle ↓ | 0.23776 ± 0.24399 | 0.248 ± 0.300 | 0.34839 ± 0.36576 | 0.231 ± 0.253 |
| Thalamus ↓ | 0.03523 ± 0.02135 | 0.029 ± 0.023 | 0.03274 ± 0.02616 | 0.030 ± 0.024 |
| CSF ↓ | 0.87751 ± 0.64126 | 0.825 ± 0.623 | 0.66480 ± 0.49668 | 0.799 ± 0.619 |

![All seven endpoints](figures/01_primary_metrics.png)

![Direction-adjusted paper comparison](figures/02_paper_difference.png)

Both SSIM means are close to the paper. LM has favorable mean amygdala and lateral ventricle errors; DCM has favorable CSF error, while other regional errors (especially lateral ventricle) are worse than the matching internal reference. This is a descriptive comparison, not equivalence testing.

## Preparation and execution

1. **Identify ADNI scans:** use the original 9,266-row split-aware reference index, with unique Image UIDs, subject/visit, diagnosis, age and sex. Obtain authorized T1-weighted images from ADNI. The private acquisition manifests are not distributed. Exact train UID counts and historical run logs were not supplied.
2. **Train/validation preprocessing:** upstream protocol comprises N4 correction, SynthStrip extraction, ANTs affine registration to MNI152, SynthSeg and WhiteStripe normalization. The local extraction pipeline checks the registered 182×218×182 one-mm grid, metadata and checksums; it calculates five normalized ROI features from paired scans. Keep validation separate from training.
3. **Auxiliary modeling:** Huber LM predicts five future volumes from baseline volumes, age, target age, sex and diagnosis. Sequence DCM personalizes the frozen Leaspy CN/MCI/AD disease-course models on chronological history. No main BrLP neural network retraining.
4. **Test staging:** use the same normalized spatial format, group chronological visits by participant, separate source/history from true future targets. Model-space transformation resamples to 1.5 mm and crop/pads to 122×146×122.
5. **Inference:** frozen VAE, UNet and ControlNet; baseline diagnosis and future age/forecasted volumes; LAS averages 64 latent samples with DDIM 25 steps. LM uses microbatch 1 and low-VRAM; DCM microbatch 4. Completion records/resume protect saved predictions.
6. **Segmentation and evaluation:** SynthSeg 2.0 fast (TF for LM, Torch for DCM); align actual future MRI to predicted grid, independently clip/normalize, evaluate SSIM/MSE and five region-wise volume differences. Score Copy of the corresponding source as a no-change baseline.
7. **Statistical analysis:** subject-cluster bootstrap, 10,000 draws seed 42, subject-weighted and target-weighted means, paired subject tests with Holm correction over seven metrics. Subgroup and association analyses are exploratory.

The frozen records hash verified for all 312 DCM outputs and the LM configuration and metrics hashes verified for all 75 outputs. The available generic code snapshot is documented separately; it is not an exact copy of the archived DCM runner/evaluation wrapper. Preprocessing operations describe upstream protocol and local input contracts, not re-audited historical logs.

## Batch, baseline and uncertainty

![DCM batches](figures/03_dcm_batch_heatmap.png)

![Copy baseline](figures/04_copy_baseline.png)

![Subject-weighted effects and CIs](figures/05_paired_effects.png)

Copy scores better on SSIM and MSE in both modes. LM improves target-weighted lateral ventricle error by 30.7% vs Copy; DCM improves this by 3.8%, but the result is not robust to equal subject weighting. No Holm-adjusted endpoint favors BrLP. See the full paired effects in the [aggregate metrics table](aggregate/metric_summary.csv).

![Baseline diagnosis](figures/06_diagnosis.png)
![Forecast horizon](figures/07_horizon.png)

Global uncertainty is inversely related to SSIM (Spearman rho −0.619 LM and −0.411 DCM) and positively related to MSE (+0.727 and +0.538). These are not voxel-level correlations.

![Global uncertainty](figures/08_uncertainty_global.png)
![Uncertainty correlations](figures/09_uncertainty_heatmap.png)

The current result archives contain CSV/JSON, not predicted MRI or genuine voxel maps. For a private manuscript-style panel, use saved aligned MRI and the raw variance and normalized error maps computed by the provided voxel routine. Do not invent MRI or reconstruct localized uncertainty from scalar means.

![Runtime](figures/10_runtime.png)
![Matched A01 targets](figures/11_matched_targets.png)

DCM averaged 109.9 s per prediction vs 202.2 s for LM. This is recorded timing, not a controlled GPU comparison. On 52 shared A01 targets, only 11 have the same source; average LM/DCM horizons are 47.90/31.79 months. Differences cannot be attributed solely to DCM.

## Data inventory and reproducibility

The authorized Drive listing contains 9 Train, 3 Validation and 8 Test archives (25.59 GB total). See [archive inventory](aggregate/dataset_inventory.json). Archive contents and historical download lists were not re-downloaded or independently validated. Obtain data using authorized ADNI access and the upstream [documentation](https://github.com/LemuelPuglisi/BrLP). The main neural networks depend on separately obtained official weights.

Regenerate aggregate-only figures from this release:

```bash
python -m pip install numpy pandas scipy matplotlib reportlab pillow
python tools/plot_aggregate.py
python tools/create_report.py
```

With the authorized private result ZIPs locally present, regenerate the statistical tables:

```bash
python tools/analyze.py --lm /private/A01_report_input.zip \
    --dcm /private/dcm_results.zip --out aggregate
python tools/plot_aggregate.py
```

For genuine private uncertainty panels, install nibabel, use the saved latent bank and matching weights to compute maps (see source_snapshot/voxel_uncertainty.py), then:

```bash
python tools/plot_voxel_panel.py --prediction /private/prediction.nii.gz \
    --truth /private/normalized.nii.gz --variance /private/raw_variance.nii.gz \
    --error /private/normalized_error.nii.gz --out /private/uncertainty_panel.png
```

## Artifact guide

- [English research report](BrLP_Phase2_Complete_Report.pdf)
- [Persian conversational presentation script](BrLP_Phase2_Persian_Presentation.md)
- [Aggregate metric summary](aggregate/metric_summary.csv): overall and per-batch/diagnosis/horizon means, SD, median, quartiles, CIs, Copy comparisons and win counts.
- [Paper comparison](aggregate/paper_comparison.csv), [matched targets](aggregate/matched_A01.csv), [uncertainty correlations](aggregate/correlations.csv), [uncertainty quartiles](aggregate/uncertainty_quartiles.csv), [horizons](aggregate/horizon_uncertainty.csv), [runtime](aggregate/runtime.csv), [batch overview](aggregate/batch_overview.csv).
- [Generic source snapshot](source_snapshot/) and [analysis/plot tools](tools/).

## Limitations and publication boundary

This evaluation is scientifically defensible as a transparent partial reproduction, not a complete reproduction or clinical validation. Hardware, input selection, horizon, segmentation backend and possible overlap with original model training differ or are unverified. Copy is a strong baseline. No complete DCM voxel map archive was supplied. We do not publish raw or generated participant MRI, segmentation, latent data, participant or image IDs, per-target tables, private manifests, private archives, raw Drive links or checkpoints. All included result tables and plots are aggregates. The historical pilot remains separate.
