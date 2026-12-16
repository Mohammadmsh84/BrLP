# Recorded run environment

The two freeze manifests are the observed package-version inventories of the successful local BrLP and standalone SynthSeg environments. They record historical dependencies (including the original fork revision) for provenance, not a guarantee of successful resolution on future systems. Install the matching CUDA build first and use separate virtual environments for BrLP and SynthSeg.

| Setting | Value |
|---|---|
| OS | WSL2 / Ubuntu |
| GPU | NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM) |
| BrLP Python | 3.11 |
| PyTorch | 2.4.1+cu118 |
| LAS sample count | 64 |
| Inference batch | 1 |
| DDIM steps | 25 |
| Base seed | 42 |
| Auxiliary model | released DCM personalized on the baseline only |
| Target conditioning | estimated target age; hypothetical MCI (not verified diagnosis) |
| Segmentation | SynthSeg 2.0, fast mode, CPU, one thread |
| SynthSeg Python / TensorFlow | 3.8 / tensorflow-cpu 2.2.0 |
| WSL resources used for segmentation | approximately 9.7 GiB RAM and 12 GiB swap |

No participant-level screening or manifest data are included.
