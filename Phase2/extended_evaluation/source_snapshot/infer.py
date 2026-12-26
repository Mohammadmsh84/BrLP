"""Phase 2, single-image Huber and sequence-aware DCM. Frozen BrLP, chunked LAS."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from progress import duration
from inputs import WEIGHTS
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from extract_lm_volumes import GROUPS, MNI
from lm_common import (
    META_DIGEST,
    REG,
    check,
    digest,
    dump,
    features,
    integer,
    limits,
    make_pair,
    predict,
    read_csv,
    reference,
    table,
    validate_metadata,
)


def read_counts(directory, record):
    segpath = directory / "segm.nii.gz"
    imgpath = directory / "normalized.nii.gz"
    seg = nib.load(segpath)
    img = nib.load(imgpath)
    for v in (seg, img):
        check(
            v.shape == (182, 218, 182) and np.allclose(v.affine, MNI, atol=1e-3),
            f"Bad baseline geometry {directory}",
        )
    labels = np.asarray(seg.dataobj)
    codes, c = np.unique(labels, return_counts=True)
    check(
        set(codes) <= {0} | {i for g in GROUPS.values() for i in g},
        f"Unexpected labels: {segpath}",
    )
    bycode = dict(zip(codes.tolist(), c.tolist()))
    counts = [sum(bycode.get(i, 0) for i in GROUPS[k]) for k in REG]
    check(min(counts) > 0, "Missing ROI: " + str(segpath))
    rec = directory / "run.json"
    if rec.exists():
        j = json.loads(rec.read_text(encoding="utf-8-sig"))
        check(
            j["subject_id"] == record["subject_id"]
            and j["image_uid"] == record["image_uid"],
            "run.json mismatch",
        )
        if "mask_voxels" in j:
            check(
                j["mask_voxels"] == int(np.count_nonzero(labels)), "mask count mismatch"
            )
    return counts


def trajectory(a, history, targets, confs, label):
    import pandas as pd
    from brlp.cli import (
        _map_to_data,
        _measure_synthseg,
        _reverse_and_correct,
        Leaspy,
        AlgorithmSettings,
    )

    records = []
    first = history[-1]
    for v in history:
        path = a.work / "processed" / v["image_uid"] / "segm.nii.gz"
        age = (
            integer(first["age"])
            + (
                integer(v["months_to_screening"])
                - integer(first["months_to_screening"])
            )
            / 12
        )
        records.append(
            dict(ID="pt", TIME=float(age), **_measure_synthseg(str(path), confs))
        )
    data = _map_to_data(pd.DataFrame(records))
    aux = Leaspy.load(
        str(
            (
                a.config.parent / confs["aux"][{1: "cn", 2: "mci", 3: "ad"}[label]]
            ).resolve()
        )
    )
    ip = aux.personalize(data, AlgorithmSettings("scipy_minimize"))
    times = [make_pair(history[-1], t, "baseline")["target_age"] for t in targets]
    check(times[0] > records[-1]["TIME"], "Non-future DCM target")
    estimates = aux.estimate({"pt": np.array(times)}, ip)["pt"]
    return np.array(_reverse_and_correct(estimates, confs), dtype=float)


def plan(a, model, lim, confs):
    variant=getattr(a,"variant","main")
    ref = reference(a.reference)
    groups = defaultdict(list)
    seen = set()
    for r in read_csv(a.work / "visits.csv"):
        validate_metadata(r, ref)
        uid = r["image_uid"]
        check(
            r["split"] == "test" and uid not in seen, "Test only. No duplicate images."
        )
        seen.add(uid)
        groups[r["subject_id"]].append(r)
    known = defaultdict(set)
    for r in ref.values():
        if r["split"] == "test":
            known[r["subject_id"]].add(r["image_uid"])
    lo, hi = lim.T
    cases = []
    for sid, group in sorted(groups.items()):
        check(
            known[sid] == {r["image_uid"] for r in group},
            f"{sid}: incomplete visit inventory vs original list",
        )
        group.sort(key=lambda r: integer(r["months_to_screening"]))
        cut = 1 if a.mode == "lm" else len(group) // 2
        history, targets = group[:cut], group[cut:]
        first = history[-1]
        if variant=="ad-as-cn" and integer(first["diagnosis"])!=3:
            continue
        base = a.work / "processed" / first["image_uid"]
        source_hashes = {}
        for h in history:
            origin = a.work / "processed" / h["image_uid"]
            counts = read_counts(origin, h)
            source_hashes[h["image_uid"]] = {
                k: digest(origin / k) for k in ("segm.nii.gz", "normalized.nii.gz")
            }
        curves = {}
        for j, target in enumerate(targets):
            row = make_pair(
                first, target, model["dx_policy"] if a.mode == "lm" else "baseline"
            )
            row.update(history=",".join(v["image_uid"] for v in history), mode=a.mode)
            netdx = (
                integer(target["diagnosis"])
                if a.network_dx == "target"
                else row["dx_baseline"]
            )
            if variant=="ad-as-cn":
                netdx=1
                row["dx_used"]=1
                row["dx_policy"]="forced_cn_from_baseline_ad"
            if variant=="copy-aux":
                output=np.array(counts,dtype=float)
                norm=(output-lo)/(hi-lo)
                row["dx_policy"]="fixed_baseline_roi_not_no_conditioning"
            elif a.mode == "lm":
                output = predict(model, features(row, counts))
                check(
                    (output > 0).all(),
                    f"Nonpositive LM forecast for {sid}. Inspect the model and inputs.",
                )
                norm = (output - lo) / (hi - lo)
            else:
                if netdx not in curves:
                    curves[netdx] = trajectory(a, history, targets, confs, netdx)
                norm = curves[netdx][j]
                output = lo + norm * (hi - lo)
                row["dx_used"] = netdx
                row["dx_policy"] = "forced_cn_from_baseline_ad" if variant=="ad-as-cn" else a.network_dx
            values = [
                row["target_age"] / 100.0,
                row["sex"] - 1.0,
                (netdx - 1) / 2.0,
            ] + norm.tolist()
            check(
                len(values) == 8 and np.isfinite(values).all(), "Invalid conditioning"
            )
            seed = (
                a.seed
                + int(
                    hashlib.sha256(
                        (sid + "|" + row["target_uid"]).encode()
                    ).hexdigest()[:8],
                    16,
                )
            ) % (2**32)
            row.update(
                network_dx=netdx,
                network_dx_policy="forced_cn" if variant=="ad-as-cn" else a.network_dx,
                case_seed=seed,
                m=a.m,
                ddim_steps=a.ddim_steps,
                batch=a.batch,
                forecast_outside_minmax=bool(((norm < 0) | (norm > 1)).any()),
                input_outside_minmax=bool(((counts < lo) | (counts > hi)).any()),
                **{f"v_{k}": v for k, v in zip(REG, norm)},
                **{f"A_{k}_voxels": v for k, v in zip(REG, counts)},
                **{f"Bhat_{k}_voxels": v for k, v in zip(REG, output.tolist())},
            )
            cases.append((row, values, source_hashes))
    check(cases, "No later visits")
    return cases


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "work", "reference", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--mode", choices=["lm", "dcm"], default="lm")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--m", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ddim-steps", type=int, default=25)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--network-dx", choices=["baseline", "target"], default="baseline")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, help="Run only the first N planned pairs")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--low-vram", action="store_true", help="Move diffusion nets off GPU during AE encode/decode")
    p.add_argument("--stop-after",type=int,help="Complete at most N new predictions, preserving the same full plan for resume")
    p.add_argument("--allow-range-flags", action="store_true", help="Explicitly accept reported out-of-range conditioning without clipping")
    p.add_argument("--variant",choices=["main","ad-as-cn","copy-aux"],default="main",
                   help="ad-as-cn is paired baseline-AD sensitivity; copy-aux retains baseline ROI conditions, NOT the paper's no-AUX model")
    p.add_argument(
        "--allow-pilot",
        action="store_true",
        help="Explicitly use a model without external validation",
    )
    a = p.parse_args()
    check(
        min(a.m, a.batch, a.ddim_steps) > 0
        and a.ddim_steps <= 1000
        and (a.limit is None or a.limit > 0),
        "Bad sampling options",
    )
    check(a.stop_after is None or a.stop_after>0, "Invalid stop-after")
    check(not a.low_vram or a.device=="cuda","Low VRAM option requires CUDA")
    return a


def main():
    import sys
    sys.path[:0]=[str(Path(__file__).resolve().parent/"BrLP/src"),str(Path(__file__).resolve().parent/"leaspy")]
    a = get_args()
    confs = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    model = json.loads(a.model.read_text(encoding="utf-8"))
    a.variant = getattr(a,"variant","main")
    check(digest(a.model)=="4d9f33416a62bb969d366d2bf1bd68ef27f95ecbf44124acb9f7eeabd1c46504",
          "Use the verified locally fitted 750-person model supplied in this kit.")
    check(model["reference_fingerprint"] == META_DIGEST, "Unknown reference")
    if model["pilot"]:
        check(
            a.allow_pilot,
            "Unvalidated model. Use --allow-pilot only for a preliminary run.",
        )
        print("WARNING: PILOT, NO HELD-OUT VALIDATION")
    lim = limits(a.config)
    check(
        np.array_equal(lim, np.asarray(model["minmax"])),
        "LM and local YAML minmax ranges differ",
    )
    weights = {
        k: (a.config.resolve().parent / confs[k]).resolve()
        for k in ("autoencoder", "unet", "controlnet")
    }
    for path in weights.values():
        check(
            path.is_file() and path.stat().st_size > 0, f"Missing local weight: {path}"
        )
    cases = plan(a, model, lim, confs)
    check(0 <= a.start < len(cases), "Start outside plan")
    total = len(cases)
    cases = cases[a.start :][: a.limit]
    print("Selected", len(cases), "of", total)
    if a.device == "cpu" and not a.dry_run:
        check(
            len(cases) == 1,
            "CPU diagnostic runs one target per invocation. Use --limit 1.",
        )
    out = a.out
    if out.exists() and not a.resume:
        raise FileExistsError("Use a new --out, or --resume only for an identical run")
    if a.resume:
        check((out / "run_config.json").is_file(), "Missing run_config.json")
    runtime_versions={}
    for package in ("torch","monai","monai-generative","numpy","nibabel","scipy"):
        try:
            runtime_versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime_versions[package]=None
    info = {
        "runtime_versions":runtime_versions,
        "pilot": model["pilot"],
        "auxiliary": a.mode,
        "variant": a.variant,
        "start": a.start,
        "total": total,
        "selected": len(cases),
        "dcm_sha": {k: digest(a.config.parent / v) for k, v in confs["aux"].items()}
        if a.mode == "dcm"
        else {},
        "runner_sha": digest(__file__),
        "common_sha": digest(Path(__file__).with_name("lm_common.py")),
        "labels_sha": digest(Path(__file__).with_name("extract_lm_volumes.py")),
        "model_sha": digest(a.model) if a.mode == "lm" else None,
        "config_sha": hashlib.sha256(
            json.dumps(
                {k: confs[k] for k in ("minmax_params", "median_corrections")},
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        "visits_sha": digest(a.work / "visits.csv"),
        "weights_sha": {k: digest(p) for k, p in weights.items()},
        "lm_dx": model["dx_policy"] if a.mode == "lm" else None,
        "network_dx": a.network_dx,
        "m": a.m,
        "batch": a.batch,
        "seed": a.seed,
        "device": a.device,
        "ddim_steps": a.ddim_steps,
        "low_vram": a.low_vram,
        "source_and_case_sha": hashlib.sha256(
            json.dumps(cases, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    }
    expected_weights={"autoencoder":WEIGHTS["autoencoder.pth"][1],
                      "unet":WEIGHTS["latentdiffusion.pth"][1],
                      "controlnet":WEIGHTS["controlnet.pth"][1]}
    check(info["weights_sha"]==expected_weights,"Local checkpoint SHA-256 differs from pinned author weights")
    if a.mode=="dcm":
        check(info["dcm_sha"]=={k:WEIGHTS[f"dcm-aux/dcm_{'nc' if k=='cn' else k}.json"][1] for k in ("cn","mci","ad")},
              "DCM weights do not match author checkpoints")
    if a.resume:
        check(
            json.loads((out / "run_config.json").read_text()) == info,
            "Resume refused: inputs, parameters or code differ",
        )
    else:
        out.mkdir(parents=True, exist_ok=False)
        table(out / "test_manifest.csv", [r for r, _, _ in cases])
        dump(out / "run_config.json", info)
    flags = sum(
        r["forecast_outside_minmax"] or r["input_outside_minmax"] for r, _, _ in cases
    )
    print(
        "PLAN_OK subjects",
        len({r["subject_id"] for r, _, _ in cases}),
        "targets",
        len(cases),
        "range_flags",
        flags,
        flush=True,
    )
    if flags:
        print(
            "Inspect flagged rows in test_manifest.csv. No clipping is performed."
        )
    if a.dry_run:
        print("DRY_RUN_OK: history and conditioning checked. No target images used.")
        return
    check(not flags or a.allow_range_flags,
          "Range flags detected. Inspect test_manifest.csv with a dry run. "
          "If proceeding with the original unclipped policy, use --allow-range-flags.")
    for v, path in weights.items():
        confs[v] = str(path)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent/"BrLP/src"))
    import torch
    from brlp import const, networks, utils
    from generative.networks.schedulers import DDIMScheduler
    from monai import transforms
    from tqdm import tqdm

    check(
        tuple(const.CONDITIONING_VARIABLES) == ("age", "sex", "diagnosis") + REG,
        "Unexpected network feature order",
    )
    check(a.device == "cpu" or torch.cuda.is_available(), "CUDA is not available")
    print("Loading frozen networks ...", flush=True)
    ae = networks.init_autoencoder(confs["autoencoder"]).to(a.device).eval()
    diffusion_device = "cpu" if a.low_vram else a.device
    unet = networks.init_latent_diffusion(confs["unet"]).to(diffusion_device).eval()
    control = networks.init_controlnet(confs["controlnet"]).to(diffusion_device).eval()
    def report_memory(tag):
        if a.device=="cuda":
            free,total = torch.cuda.mem_get_info()
            print(f"GPU_MEMORY {tag}: free {free/2**30:.2f} / {total/2**30:.2f} GiB", flush=True)
    report_memory("networks_loaded")
    tr = transforms.Compose(
        [
            transforms.CopyItemsD(keys={"image_path"}, names=["image"]),
            transforms.LoadImageD(image_only=True, keys=["image"]),
            transforms.EnsureChannelFirstD(keys=["image"]),
            transforms.SpacingD(pixdim=const.RESOLUTION, keys=["image"]),
            transforms.ResizeWithPadOrCropD(
                spatial_size=const.INPUT_SHAPE_AE, mode="minimum", keys=["image"]
            ),
            transforms.ScaleIntensityD(minv=0, maxv=1, keys=["image"]),
        ]
    )

    @torch.no_grad()
    def sample_latents(start_z, start_age, context, n):
        # Same DDIM scheduler/controlnet denoising as official sampling.py;
        # returning all final latents enables chunked LAS and uncertainty.
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            schedule="scaled_linear_beta",
            beta_start=0.0015,
            beta_end=0.0205,
            clip_sample=False,
        )
        scheduler.set_timesteps(num_inference_steps=a.ddim_steps)
        sz = start_z.unsqueeze(0).to(a.device)
        age_map = (
            torch.tensor([start_age / 100], device=a.device)
            .view(1, 1, 1, 1, 1)
            .expand(1, 1, *sz.shape[-3:])
        )
        cond = torch.cat((sz, age_map), dim=1).repeat(n, 1, 1, 1, 1)
        ctx = context.view(1, 1, -1).to(a.device).repeat(n, 1, 1)
        z = torch.randn(n, *sz.shape[1:], device=a.device)
        for t in scheduler.timesteps:
            with torch.cuda.amp.autocast(enabled=a.device == "cuda"):
                ts = torch.as_tensor(t, device=a.device).reshape(1).repeat(n)
                down, mid = control(
                    x=z.float(), timesteps=ts, context=ctx, controlnet_cond=cond.float()
                )
                noise = unet(
                    x=z.float(),
                    timesteps=ts,
                    context=ctx.float(),
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid,
                )
                z, _ = scheduler.step(noise, t, z)
        return z.float().cpu()

    @torch.no_grad()
    def decode(z):
        unpadded = utils.to_vae_latent_trick(z.cpu())
        v = ae.decode_stage_2_outputs(unpadded.unsqueeze(0).to(a.device))
        vol = (
            utils.to_mni_space_1p5mm_trick(v.squeeze(0).cpu())
            .squeeze(0)
            .numpy()
            .astype(np.float32)
        )
        if not np.isfinite(vol).all():
            raise ValueError("Non-finite model prediction")
        return vol

    completed=0
    newly_done=0
    run_started=time.monotonic()
    elapsed_cases=[]
    for row, values, source_hashes in cases:
        tic = time.monotonic()
        sid = row["subject_id"]
        uid = row["target_uid"]
        base = a.work / "processed" / row["baseline_uid"]
        dest = out / "predictions" / sid / uid
        if dest.exists():
            done = json.loads((dest / "complete.json").read_text())
            check(
                a.resume
                and done["target_uid"] == uid
                and all(digest(dest / f) == h for f, h in done["sha256"].items()),
                "Existing output cannot be verified",
            )
            completed+=1
            print(f"VERIFIED_SKIP {completed}/{len(cases)}", sid, uid,flush=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="." + uid + ".partial-", dir=dest.parent))
        torch.manual_seed(row["case_seed"])
        np.random.seed(row["case_seed"])
        context = torch.tensor(values, dtype=torch.float32)
        print(f"TARGET {completed+1}/{len(cases)} {sid}/{uid}",flush=True)
        if a.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            x = (
                tr({"image_path": str(base / "normalized.nii.gz")})["image"]
                .unsqueeze(0)
                .to(a.device)
            )
            z0 = ae.encode(x)[0]
            z0 = transforms.DivisiblePad(k=4, mode="constant")(z0.squeeze(0)).float()
            del x
            if a.low_vram:
                ae.to("cpu")
                torch.cuda.empty_cache()
                unet.to(a.device)
                control.to(a.device)
                report_memory("diffusion_on_gpu")
            chunks = []
            sample_start=time.monotonic()
            for i in range(0, a.m, a.batch):
                n = min(a.batch, a.m - i)
                chunks.append(sample_latents(z0, row["baseline_age"], context, n))
                done=i+n
                elapsed=time.monotonic()-sample_start
                remaining=elapsed*(a.m-done)/done
                if i==0 or done==a.m or done%4==0:
                    print(f"LAS {sid}/{uid} {done}/{a.m} ({done/a.m:.1%}) | sampling elapsed {duration(elapsed)} | sampling ETA {duration(remaining)}",flush=True)
            sampling_seconds=time.monotonic()-sample_start
            z = torch.cat(chunks)
            check(
                len(z) == a.m and bool(torch.isfinite(z).all()), "Invalid LAS latents"
            )
            avg = z.mean(0)
            if a.device == "cpu":
                del control, unet
                import gc, ctypes

                gc.collect()
                if hasattr(ctypes.CDLL(None), "malloc_trim"):
                    ctypes.CDLL(None).malloc_trim(0)
            if a.low_vram:
                # The 8GB laptop holds only the network needed at each stage.
                del z0
                unet.to("cpu")
                control.to("cpu")
                torch.cuda.empty_cache()
                ae.to(a.device)
                report_memory("autoencoder_on_gpu")
            decode_start=time.monotonic()
            raw = decode(avg)
            decode_seconds=time.monotonic()-decode_start
            unc = float(z.std(dim=0, unbiased=True).mean()) if a.m > 1 else None
        mri = nib.Nifti1Image(raw, const.MNI152_1P5MM_AFFINE)
        mri = utils.percnorm_nifti(mri, 5, 99.5)
        mri = utils.apply_mask(mri, nib.load(str(base / "segm.nii.gz")))
        arr = mri.get_fdata(dtype=np.float32)
        check(
            np.isfinite(arr).all() and np.ptp(arr) > 0, "Degenerate or non-finite MRI"
        )
        nib.save(nib.Nifti1Image(arr, mri.affine), tmp / "prediction.nii.gz")
        np.savez_compressed(
            tmp / "las_latents.npz", latents=z.numpy(), mean=avg.numpy()
        )
        dump(tmp / "uncertainty.json", {"m": a.m, "global_latent_uncertainty": unc})
        dump(
            tmp / "metadata.json",
            dict(
                **row,
                pilot=model["pilot"],
                auxiliary=a.mode,
                conditioning=dict(zip(const.CONDITIONING_VARIABLES, values)),
                source_sha=source_hashes,
                model_sha=info["model_sha"],
                runtime_seconds=time.monotonic() - tic,
                sampling_seconds=sampling_seconds,
                decode_seconds=decode_seconds,
                device=a.device,
                torch_version=str(torch.__version__),
            ),
        )
        files = {f.name: digest(f) for f in tmp.iterdir()}
        dump(tmp / "complete.json", {"target_uid": uid, "sha256": files})
        tmp.rename(dest)
        seconds=time.monotonic()-tic
        completed+=1
        newly_done+=1
        elapsed_cases.append(seconds)
        eta=(sum(elapsed_cases)/len(elapsed_cases))*(len(cases)-completed)
        peak=torch.cuda.max_memory_reserved()/2**30 if a.device=="cuda" else None
        print("SAVED", sid, uid, round(seconds,2), "s", flush=True)
        print(f"INFERENCE_PROGRESS {completed}/{len(cases)} ({completed/len(cases):.1%}) | elapsed {duration(time.monotonic()-run_started)} | ETA batch {duration(eta)} | peak reserved GPU {peak if peak is None else round(peak,2)} GiB",flush=True)
        if a.stop_after is not None and newly_done>=a.stop_after and completed<len(cases):
            print(f"PAUSED_OK {completed}/{len(cases)}; resume the identical command with --resume, omit --stop-after",flush=True)
            return
    print(f"INFERENCE_COMPLETE {completed}/{len(cases)}",flush=True)


if __name__ == "__main__":
    main()
