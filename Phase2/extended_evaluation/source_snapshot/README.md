# Available local implementation snapshot

Generic local Python scripts from the Phase 2 single-image experiment package. This snapshot documents the implemented workflow, rather than claiming exact hash identity to the later DCM runner. It requires the separately obtained upstream BrLP, Leaspy, SynthSeg, official checkpoints and authorized local data/configuration/manifest files. See the upstream project and the private original experiment for the full execution environment. No private paths, records, images, actual manifests or model weights are distributed here.

- extract_lm_volumes.py: split/volume extraction from normalized registered MRI and segmentation.
- lm_common.py, inputs.py: validation and input staging helpers.
- infer.py: fixed-network inference, LAS, per-target output and resume.
- eval_batch.py, self-contained-evaluation/evaluate.py: segmentation and evaluation.
- seg_io.py, seg_net.py: segmentation helpers.
- queue_single_image.py: single-image scheduling, resume and progress.
- voxel_uncertainty.py: decode saved latent bank, raw variance vs normalized squared-error analysis.

The later DCM freeze records an independent runner and wrapper SHA. No assertion is made that this snapshot can reproduce the DCM run byte-for-byte. The aggregate analysis tools operate independently on the authorized results archives.
