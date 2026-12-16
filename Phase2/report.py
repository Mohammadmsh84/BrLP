#!/usr/bin/env python3
"""Build a reproducible report from actual evaluator CSV files only."""
from pathlib import Path
import argparse, csv, json, math

METRICS = {
    'mse': ('MSE', '0.004 ± 0.002'),
    'ssim': ('SSIM', '0.914 ± 0.028'),
    'mae_hippocampus_pctpt': ('Hippocampus MAE (% points)', '0.022 ± 0.021'),
    'mae_amygdala_pctpt': ('Amygdala MAE (% points)', '0.015 ± 0.013'),
    'mae_lateral_ventricle_pctpt': ('Lateral ventricle MAE (% points)', '0.248 ± 0.300'),
    'mae_thalamus_pctpt': ('Thalamus MAE (% points)', '0.029 ± 0.023'),
    'mae_csf_pctpt': ('CSF MAE (% points)', '0.825 ± 0.623'),
    'mse_brain_union': ('Foreground MSE (extra)', '—'),
    'ssim_brain_union': ('Foreground SSIM (extra)', '—'),
    'global_latent_uncertainty': ('Global latent uncertainty (Eq. 3)', '—'),
    'spearman_voxel_uncertainty_vs_sq_error': ('Voxel uncertainty vs squared error (Spearman)', '0.63 ± 0.11 (Sec. 5.6.3)'),
}


def summary(path, method):
    with (path/'metrics_summary.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or any(r['method']!=method for r in rows):
        raise ValueError(f'Unexpected method in {path}')
    return {r['metric']:r for r in rows}


def subject_rows(path):
    with (path/'metrics_per_subject.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def fmt(row):
    if not row or int(row['n'])==0 or not row['mean']:
        return 'Not available'
    sd=row['sample_sd']
    return f"{float(row['mean']):.6g}" + (f" ± {float(sd):.6g}" if sd and math.isfinite(float(sd)) else '') + f" (n={row['n']})"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--persistence',type=Path,required=True)
    p.add_argument('--evaluation',type=Path)
    p.add_argument('--run-config',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    persist=summary(a.persistence,'persistence')
    subjects=subject_rows(a.persistence)
    brlp=summary(a.evaluation,'brlp') if a.evaluation else {}
    run=json.loads(a.run_config.read_text()) if a.run_config else None
    if a.evaluation:
        if not run:
            p.error('--run-config is required for a BrLP report')
        def key(rows):
            return {(r['subject_id'],r['baseline_uid'],r['gt_uid']) for r in rows}
        if key(subjects)!=key(subject_rows(a.evaluation)):
            raise ValueError('BrLP and persistence must use identical held-out pairs')
    lines=['# Phase 2 — BrLP MRI progression pilot','',
           '**Status: '+('BrLP and persistence evaluated on matched held-out pairs.' if brlp else 'Persistence evaluated; BrLP inference NOT run. No BrLP metrics are available.')+'**','',
           f'Number of distinct subjects: {len(subjects)}; one baseline and one held-out later MRI per subject.','',
           '## Methods','',
           '- Persistence control: use the baseline MRI and its segmentation as the unchanged forecast. It is not a BrLP prediction.',
           '- BrLP: upstream architecture, official pretrained checkpoints, single baseline MRI, DCM auxiliary trajectories, latent diffusion + ControlNet, DDIM denoising and LAS. The target MRI is used only during evaluation.',
           '- Paper metric convention: MSE, SSIM, and region-volume MAE in percentage points of total segmented brain volume. Independent evaluator: 1.5 mm common MNI grid, per-image brain-percentile intensity normalization, 3D Gaussian SSIM, nearest-neighbor segmentation resampling, volumes from native labels. Protocol JSON records exact conventions.',
           '- Predicted segmentations must be computed from the model-generated MRI using SynthSeg, independently of reference segmentation.','',
           '## Metrics (mean ± sample SD)','',
           '| Metric | Persistence | BrLP pilot | Published BrLP (reference only) |',
           '|---|---:|---:|---:|']
    for name,(label,reference) in METRICS.items():
        lines.append(f'| {label} | {fmt(persist.get(name))} | {fmt(brlp.get(name))} | {reference} |')
    lines += ['', 'Published reference: Table 2, all subjects, single-image setting (except the explicitly labeled Sec. 5.6.3 uncertainty reference). Different cohort, follow-up lengths, single-image auxiliary model (Huber LM vs the released DCM), and potentially normalization/segmentation conventions; do not rank performance across those columns.','',
              '## Limitations and interpretation','',
              '- Small pilot: do not infer clinical utility or statistical significance from this sample. Strong persistence scores are plausible over short follow-up and do not establish superiority.',
              '- Age and diagnosis provenance must be recorded. Estimated target ages and hypothetical diagnosis are experimental conditions, not verified diagnoses.',
              '- Check training/test subject overlap with the original authors before calling this independent validation. ADNI was included in the original training dataset.',
              '- Uncertainty requires multiple LAS draws; voxel-level correlation is available only if the optional variance map is generated. The paper’s group-level mixed-effects analyses and clinical-trial simulations cannot be reproduced with one pair per subject.',
              '- Complete the course Phase 2 requirements with actual inference, reproducible configuration, comparison to a control, visual error panels, and explicit discussion of deviations.','']
    if run:
        lines += ['## Actual inference configuration','', 'Source revision: '+str(run.get('upstream_commit')), '', 'Device: '+str(run.get('gpu') or run.get('device')), '', f"LAS m={run.get('m')}, chunk={run.get('batch')}, DDIM steps={run.get('ddim_steps')}, seed={run.get('seed')}.",'', 'Checkpoint SHA256 and per-case conditioning provenance are in predictions/run_config.json.','']
    else:
        lines += ['## Blockers','', 'All four official weight downloads need valid access; a CUDA inference environment and independent SynthSeg segmentation are also required. The actual state is documented in the private download status JSON. No generated MRI/BrLP or uncertainty result is included.','']
    lines += ['## Source','', 'Puglisi et al., Brain Latent Progression, arXiv:2502.08560v2: https://arxiv.org/abs/2502.08560v2', '', 'Official code: https://github.com/LemuelPuglisi/BrLP', '']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text('\n'.join(lines),encoding='utf-8')
    print('Report:',a.output)


if __name__=='__main__':
    main()
