# Phase 2 — BrLP longitudinal MRI experiments

## Extended evaluation (26 December 2026)

**Completed:** 75 single-image LM predictions in A01 and 312 sequence-aware DCM predictions across A01, A02, B01, C01, C02 and C03. There are 335 unique target scans from 120 unique individuals. These are separate configurations, not pooled results.

| Metric | LM A01 | DCM (six batches) |
|---|---:|---:|
| SSIM ↑ | 0.9122 | 0.9136 |
| MSE ↓ | 0.00461 | 0.00474 |
| Hippocampus ↓ | 0.02267 | 0.02637 |
| Amygdala ↓ | 0.01404 | 0.01869 |
| Lateral ventricle ↓ | 0.23776 | 0.34839 |
| Thalamus ↓ | 0.03523 | 0.03274 |
| CSF ↓ | 0.87751 | 0.66480 |

![Extended seven-metric study](extended_evaluation/figures/01_primary_metrics.png)

- [Extended evaluation documentation and all figures](extended_evaluation/README.md)
- [Complete English research report (PDF)](extended_evaluation/BrLP_Phase2_Complete_Report.pdf)
- [Persian conversational presentation script](extended_evaluation/BrLP_Phase2_Persian_Presentation.md)
- [All aggregate statistics and archive inventory](extended_evaluation/aggregate/)
- [Reproducible analysis and figure tools](extended_evaluation/tools/) and [available generic source snapshot](extended_evaluation/source_snapshot/)

SSIM is close to the matching paper references, but Copy is a strong baseline. The data support a transparent partial reproduction, not clinical or exact benchmark validation. **No participant-level data or private MRI archives are released.** New uncertainty plots are based on scalar uncertainty; genuine voxel maps require the original saved MRI and latent banks.

---

## Historical three-subject pilot

The original pilot report is retained below for reference. It is not pooled with the extended study.

Reproduction of Brain Latent Progression (BrLP) on three longitudinal T1-weighted MRI pairs for a biomedical image analysis project. The official released weights were used for inference, not retraining. One baseline MRI was used per subject; ground-truth follow-up images were reserved for evaluation.

**Status:** GPU inference, SynthSeg segmentation, evaluation and private results verification completed. Public release contains only generic source code and aggregate statistics. This is a limited pilot, not an exact reproduction of the published experiment or a clinical validation.

## Results at a glance

Mean ± sample SD; n = 3. Published reference: BrLP Table 2, all subjects, internal single-image setting.

| Metric | BrLP pilot | Persistence control | Paper |
|---|---:|---:|---:|
| MSE ↓ | 0.002533 ± 0.000489 | 0.001136 ± 0.000356 | 0.004 ± 0.002 |
| SSIM ↑ | 0.928598 ± 0.006959 | 0.962833 ± 0.005377 | 0.914 ± 0.028 |
| Hippocampus MAE ↓ | 0.027659 ± 0.007527 | 0.004377 ± 0.000948 | 0.022 ± 0.021 |
| Amygdala MAE ↓ | 0.013065 ± 0.009935 | 0.000912 ± 0.000603 | 0.015 ± 0.013 |
| Lateral ventricle MAE ↓ | 0.058580 ± 0.020839 | 0.085304 ± 0.086395 | 0.248 ± 0.300 |
| Thalamus MAE ↓ | 0.039659 ± 0.026495 | 0.002498 ± 0.002594 | 0.029 ± 0.023 |
| CSF MAE ↓ | 1.846500 ± 0.344636 | 0.022930 ± 0.014196 | 0.825 ± 0.623 |

Regional MAE: percentage points of total segmented brain volume. Six of seven pilot means lie within one reported SD of the paper's mean. This is a descriptive heuristic, not a significance or equivalence test. Persistence performs better in six of the seven local metrics.

![Mean and standard deviation of the seven BrLP, persistence and paper metrics](figures/primary_metrics.png)

Voxel uncertainty correlation was close to zero in the pilot (−0.024629 ± 0.080897 vs. 0.630 ± 0.110 in Section 5.6.3). CSF error is also substantially worse than the published reference. These findings are retained in the report.

## Project files

| Path | Contents |
|---|---|
| [REPORT.md](REPORT.md) | Complete public research report: method, metrics, comparisons, figures, limits and scaling plan |
| [REPRODUCE.md](REPRODUCE.md) | Installation and actual inference/segmentation/evaluation steps |
| [aggregate/](aggregate/) | Aggregate BrLP and persistence summaries; comparisons with Tables 1–3 and uncertainty |
| [figures/](figures/) | Aggregate visualizations only |
| [environment/](environment/) | Observed dependency versions and run settings |
| [run_brlp.py](run_brlp.py) | Memory-bounded pretrained inference with LAS and uncertainty |
| [segment_predictions.py](segment_predictions.py), [segment_standalone.sh](segment_standalone.sh) | FreeSurfer/Docker and standalone CPU SynthSeg options |
| [evaluate.py](evaluate.py), [report.py](report.py) | Evaluation against held-out MRI and persistence; private report generation |
| [tests/](tests/) | CPU-only metric and validation tests |

## Reproduce locally

Follow [REPRODUCE.md](REPRODUCE.md). The successful pilot used an RTX 4060 Laptop GPU with 8 GB VRAM, Python 3.11, PyTorch 2.4.1+cu118, 25 DDIM steps, LAS m=64, batch size 1 and seed 42. A separate Python 3.8 SynthSeg 2.0 CPU environment segmented each generated MRI.

The released DCM auxiliary model was personalized only on the baseline, unlike the paper's single-image Huber LM setting. Target ages were estimated and MCI was an explicitly hypothetical condition, not verified diagnosis. Original-training overlap remains unknown. See the report for the full methodological caveats.

## Data-use boundary

This repository is public. Do not commit the original or generated participant-level MRI, segmentations, uncertainty maps, latent arrays, per-subject CSVs, metadata, actual manifests, private report, private ZIP, or model weights. Obtain authorized data/weights separately and keep the full results in a restricted location. The public figures are plots of summary statistics, not subject-level images. See the [ADNI Data Use Agreement](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf).

Upstream: [official BrLP repository](https://github.com/LemuelPuglisi/BrLP), revision `9571d28b4e8657c5b57b4dc52c3672acba5334ba`; [reference paper](https://arxiv.org/abs/2502.08560v2).
