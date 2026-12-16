# Phase 2 — Brain Latent Progression reproduction pilot

This project evaluates the official pretrained BrLP model on three longitudinal T1-weighted MRI pairs. A second baseline, **persistence**, uses the baseline MRI unchanged. The follow-up MRI is held out from inference and used only to score the predictions. No model was retrained.

**Conclusion:** Six of the seven pilot means fall within one reported standard deviation of the corresponding published mean (a descriptive check only). However, CSF error is substantially higher and voxel-level uncertainty is not predictive of error on these three cases. Persistence outperforms BrLP in six of seven metrics on the same subjects. These are valid pilot findings, not a statistically established reproduction or a clinical validation.

## Data and method

- Three subjects, two preprocessed T1w scans per subject; approximately two years of follow-up. The experiment conditions were estimated ages and hypothetical MCI for all three cases, not verified diagnoses.
- The released DCM auxiliary model was personalized on baseline only. This differs from the Huber linear model used in the paper's single-image experiment.
- Official released autoencoder, UNet, ControlNet and DCM assets; upstream revision `9571d28b4e8657c5b57b4dc52c3672acba5334ba`.
- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM); WSL Ubuntu; Python 3.11; PyTorch 2.4.1+cu118.
- 25 DDIM steps, LAS 64 draws, inference batch size 1, base seed 42. The final image is the decoder output of the average latent, postprocessed with the baseline mask.
- CPU SynthSeg 2.0 fast mode in a separate Python 3.8 / TensorFlow CPU 2.2 environment, one thread. WSL had 9.7 GiB RAM and 12 GiB swap. The generated images were segmented separately from the references.

## Evaluation protocol

Image metrics use the 122 × 146 × 122 MNI grid at 1.5 mm isotropic spacing. MRI is resampled linearly and labels by nearest neighbor. Each image is clipped and scaled with its own foreground P1–P99 limits; outside its segmentation the intensity is zeroed. Compute whole-grid MSE and 3D Gaussian SSIM (window 11, sigma 1.5, data range 1, population covariance). Also report metrics over the foreground union. Regional volume is measured from the original segmentation grid; region percentage = 100 × regional voxel count / all nonzero label voxels. Regional MAE is the absolute error of that percentage in percentage points, averaged over cases. Bilateral label sets are hippocampus 17/53, amygdala 18/54, lateral ventricle 4/43, thalamus 10/49, CSF 24. Across-case standard deviations use ddof=1.

This is an independently specified implementation, not a byte-for-byte reconstruction of the paper's evaluation protocol.

## Main results

Mean ± sample SD. Lower MSE and regional MAE, higher SSIM are preferred. Reference: Puglisi et al. (2025), Table 2, all subjects, internal single-image test. The pilot has n=3; the published cohort and protocol differ.

| Metric | BrLP pilot | Persistence | Paper Table 2 | Change vs paper |
|---|---:|---:|---:|---:|
| MSE | 0.002533 ± 0.000489 | 0.001136 ± 0.000356 | 0.004 ± 0.002 | -36.7% |
| SSIM | 0.928598 ± 0.006959 | 0.962833 ± 0.005377 | 0.914 ± 0.028 | +1.6% |
| Hippocampus MAE | 0.027659 ± 0.007527 | 0.004377 ± 0.000948 | 0.022 ± 0.021 | +25.7% |
| Amygdala MAE | 0.013065 ± 0.009935 | 0.000912 ± 0.000603 | 0.015 ± 0.013 | -12.9% |
| Lateral ventricle MAE | 0.058580 ± 0.020839 | 0.085304 ± 0.086395 | 0.248 ± 0.300 | -76.4% |
| Thalamus MAE | 0.039659 ± 0.026495 | 0.002498 ± 0.002594 | 0.029 ± 0.023 | +36.8% |
| CSF MAE | 1.846500 ± 0.344636 | 0.022930 ± 0.014196 | 0.825 ± 0.623 | +123.8% |


![Aggregate comparison of the seven primary metrics](figures/primary_metrics.png)

Percentage change describes the metric value, not overall performance. The one-SD check is a descriptive heuristic, not a confidence interval or equivalence test.

The paper's Table 1 DCM+LAS configuration and Table 3 external single-image values are included in the comparison CSV as additional context. Neither exactly matches this single-baseline DCM experiment.

## Additional metrics and interpretation

| Metric | BrLP pilot | Persistence | Published comparison |
|---|---:|---:|---:|
| Foreground MSE | 0.009044 ± 0.002001 | 0.004057 ± 0.001375 | — |
| Foreground SSIM | 0.852763 ± 0.011674 | 0.935662 ± 0.007126 | — |
| Global latent uncertainty (Eq. 3) | 0.153309 ± 0.020299 | — | No single reference |
| Voxel Spearman (Eq. 4 / Sec. 5.6.3) | -0.024629 ± 0.080897 | — | 0.630 ± 0.110 |

![Aggregate voxel uncertainty comparison](figures/uncertainty_comparison.png)

MSE and SSIM are numerically favorable versus published values, and amygdala error is close. Hippocampus and thalamus errors are modestly worse. CSF MAE is 2.24× the reference; the model overestimates the CSF proportion in all three cases. Voxel uncertainty has near-zero correlation with observed error and cannot be considered a validated reliability measure here. Our uncertainty maps are computed around the decoded latent mean before final intensity postprocessing, and foreground-union squared error uses normalized MRI. This protocol difference is a possible contributor, not a proved explanation.

Compared with the local persistence control, only lateral-ventricle MAE improves on average (31.3% lower; 2/3 cases). The control has better whole-grid and foreground-only image metrics and four other regional MAEs. Over a short interval, unchanged baseline anatomy is a strong control. In the inspected orthogonal slices, BrLP preserves broad anatomical structure while smoothing fine cortical detail and producing errors around tissue interfaces. These observations are qualitative, not clinical diagnoses.

All MRI generation and segmentation files were present; ZIP checks passed. Evaluation was re-run against the original GT and segmentations; maximum numeric CSV deviation was <1.2e-7 and regional volumes matched exactly. The 64 latent arrays per case and global uncertainty were also checked. This verifies saved evaluation calculations rather than repeating GPU inference or independent manual segmentation.

## Reproducibility

Use the existing project source and the actual environment pins. Keep licensed inputs and model assets local. See [the reproduction guide](REPRODUCE.md) for standalone SynthSeg installation and recovery steps, and the [exact aggregate tables](aggregate/). The private pair manifest and hashes record the exact run; never invent diagnoses or select conditioning based on target-image performance.

## Limitations and next steps

The three subjects are not a sufficiently large, confirmed independent test set. Original training included ADNI, so overlap must be checked. Exact diagnoses and exact ages are missing, and DCM differs from the paper's Huber LM. SynthSeg automatic QC and segmentations are not manual ground truth. Follow-up length and the independently specified normalization, masking and segmentation settings limit comparability with the reference. Whole-brain MSE/SSIM also benefit from background similarity. Longitudinal mixed-effects analyses, clinical trial simulations and population-level significance testing in the paper cannot be reproduced with three pairs.

Scale to 9, then 15, then 30 unique subjects with verified diagnosis and matched preprocessing/acquisition, balanced CN/MCI/AD where feasible. Restrict to one suitable 3D T1w per visit with two visits about two years apart; verify metadata before downloading. Keep a fixed evaluation split and protocol; do not tune on test GT.

## References and data-use boundary

- [BrLP paper, arXiv:2502.08560v2](https://arxiv.org/abs/2502.08560v2), §§4.5–4.8, 5.2, 5.6.3, Tables 1–3.
- [Official BrLP repository](https://github.com/LemuelPuglisi/BrLP).
- [Official SynthSeg repository](https://github.com/BBillot/SynthSeg).
- [ADNI Data Use Agreement](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf).

Only aggregate, non-participant-level results and generic code are intended for the public repository. Participant-level original and derived MRI, segmentations, per-case visualizations, dates, manifests and raw archives stay restricted to authorized users; no public redistribution. Any permitted subject-level release requires appropriate ADNI authorization.
