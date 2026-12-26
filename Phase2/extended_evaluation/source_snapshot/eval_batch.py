"""Segment predictions once. Use the author's original image alignment, percentiles, rounding and label map."""

import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from lm_common import check, table, read_csv, digest, dump
from inputs import ROOT, SS_SHA, bundle
from extract_lm_volumes import MNI

original = ROOT / "self-contained-evaluation"
mod = importlib.util.spec_from_file_location("puglisi_eval", original / "evaluate.py")
p = importlib.util.module_from_spec(mod)
mod.loader.exec_module(p)
cmap = {
    int(k): v
    for k, v in json.loads((original / "synthseg_code_map.json").read_text()).items()
}


def validseg(path):
    im = nib.load(path)
    a = np.asarray(im.dataobj)
    check(
        a.ndim == 3
        and np.isfinite(a).all()
        and set(np.unique(a)) <= set(cmap)
        and np.count_nonzero(a) > 0,
        "Bad labels " + str(path),
    )
    check(
        all(
            any(
                (a == i).any()
                for i, k in cmap.items()
                if k.replace("left_", "").replace("right_", "") == reg
            )
            for reg in p.REGIONS
        ),
        "Missing ROI " + str(path),
    )


def checkedimage(path, real=False):
    im = nib.load(path)
    data = im.get_fdata(dtype=np.float32)
    check(
        np.isfinite(data).all() and np.ptp(data) > 0 and data.ndim == 3,
        "Invalid MRI " + str(path),
    )
    if real:
        check(
            data.shape == (182, 218, 182) and np.allclose(im.affine, MNI, atol=1e-3),
            "Bad geometry " + str(path),
        )
    return im


def score(pred, gt, pseg, gseg):
    true = p.percnorm_nifti(p.nib_align(gt, pred))
    pred = p.percnorm_nifti(pred)
    vals = p.compute_quant_metrics(pred, true) | p.compute_volumes_errors(
        str(pseg), str(gseg), cmap
    )
    check(np.isfinite(list(vals.values())).all(), "Nonfinite metric")
    return vals


def panel(out, base, pred, gt):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (3 * 280, 320), "black")
    draw = ImageDraw.Draw(canvas)
    for i, (tag, im) in enumerate(
        [
            ("Source", p.nib_align(base, pred)),
            ("BrLP", pred),
            ("Ground truth", p.nib_align(gt, pred)),
        ]
    ):
        a = p.percnorm_nifti(im).get_fdata()
        a = np.rot90(a[:, :, a.shape[2] // 2])
        y = ((a - a.min()) * 255 / max(1e-12, np.ptp(a))).astype("uint8")
        img = Image.fromarray(y)
        img = img.resize((244, 292))
        canvas.paste(img, (i * 280 + 18, 24))
        draw.text((i * 280 + 18, 4), tag)
    canvas.save(out)


def evaluate(a):
    run, root, out = a.run, a.work, a.out
    info = json.loads((run / "run_config.json").read_text())
    rows = read_csv(run / "test_manifest.csv")
    check(
        info["visits_sha"] == digest(root / "visits.csv")
        and info["selected"] == len(rows),
        "Dataset mismatch",
    )
    tag = bundle(a.batch)
    check(
        digest(ROOT / "manifests" / tag / "visits.csv") == info["visits_sha"],
        "Wrong batch",
    )
    expected = {
        (x["subject_id"], x["baseline_uid"], x["target_uid"], x["history"])
        for x in read_csv(ROOT / "targets.csv")
        if x["batch"] == tag and x["mode"] == info["auxiliary"]
    }
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        info,
        batch_name=tag,
        eval_sha=digest(original / "evaluate.py"),
        map_sha=digest(original / "synthseg_code_map.json"),
        wrapper_sha=digest(__file__),
        seg_sha=SS_SHA,
        seg="SynthSeg 2.0 standard fast / " + a.backend,
        port_sha=[digest(ROOT / f) for f in ("seg_io.py", "seg_net.py")]
        if a.backend == "torch"
        else [],
    )
    manifest = out / "eval_config.json"
    if manifest.exists():
        check(json.loads(manifest.read_text()) == spec, "Use a new output directory")
    dump(manifest, spec)
    segdir = out / "segmentations"
    segdir.mkdir(exist_ok=True)
    files = []
    for r in rows:
        sid, u, t = r["subject_id"], r["baseline_uid"], r["target_uid"]
        check((sid, u, t, r["history"]) in expected, "Unexpected target")
        d = run / "predictions" / sid / t
        done = json.loads((d / "complete.json").read_text())
        check(
            done["target_uid"] == t
            and all(digest(d / k) == v for k, v in done["sha256"].items()),
            "Unverified prediction",
        )
        meta = json.loads((d / "metadata.json").read_text())
        check(
            all(str(meta[k]) == v for k, v in r.items()), "Prediction metadata mismatch"
        )
        files.append((r, d, segdir / (t + ".nii.gz"), meta))
    h5 = ROOT / "SynthSeg/models/synthseg_2.0.h5"
    check(digest(h5) == SS_SHA, "SynthSeg weights")
    for _, _, s, _ in files:
        if s.exists():
            try:validseg(s)
            except Exception:
                import time
                s.rename(s.with_name(s.name+".incomplete-"+str(time.time_ns())))
                print("QUARANTINED_INCOMPLETE_SEG",s,flush=True)
    pending = [(d / "prediction.nii.gz", s) for _, d, s, _ in files if not s.exists()]
    if pending:
        for i, k in enumerate(("images", "outputs")):
            (out / (k + ".txt")).write_text(
                "".join(str(pair[i].resolve()) + "\n" for pair in pending)
            )
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS=str(a.threads),
            TF_NUM_INTRAOP_THREADS=str(a.threads),
            TF_NUM_INTEROP_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        env.pop("PYTHONPATH", None)
        if a.backend == "tensorflow":
            subprocess.run(
                [
                    a.segpython,
                    ROOT / "SynthSeg/scripts/commands/SynthSeg_predict.py",
                    "--i",
                    out / "images.txt",
                    "--o",
                    out / "outputs.txt",
                    "--fast",
                    "--cpu",
                    "--threads",
                    str(a.threads),
                ],
                check=True,
                env=env,
            )
        else:
            import tempfile, shutil

            with tempfile.TemporaryDirectory() as tmp:
                env.update(
                    SEG_WORK=tmp, SEG_THREADS=str(a.threads), TF_CPP_MIN_LOG_LEVEL="2"
                )

                def stage(action, image, dest):
                    exe, script = (
                        (a.segpython, "seg_io.py")
                        if action in ("pre", "post", "export")
                        else (sys.executable, "seg_net.py")
                    )
                    subprocess.run(
                        [exe, ROOT / script, action, image.parent, dest],
                        env=env,
                        check=True,
                    )

                stage("export", *pending[0])
                stage("check", *pending[0])
                shutil.copyfile(
                    Path(tmp) / "segmentation_check.json",
                    out / "segmentation_check.json",
                )
                for i, (image, dest) in enumerate(pending):
                    print("SEG", i + 1, len(pending), flush=True)
                    for action in ("pre", "network", "post"):
                        stage(action, image, dest)
                    validseg(dest)
    records = []
    for i, (r, d, s, meta) in enumerate(files):
        u, t = r["baseline_uid"], r["target_uid"]
        base, gt = [root / "processed" / x for x in (u, t)]
        for path in (s, base / "segm.nii.gz", gt / "segm.nii.gz"):
            validseg(path)
        pred = checkedimage(d / "prediction.nii.gz")
        target = checkedimage(gt / "normalized.nii.gz", True)
        start = checkedimage(base / "normalized.nii.gz", True)
        metrics = score(pred, target, s, gt / "segm.nii.gz")
        same = score(
            p.nib_align(start, pred), target, base / "segm.nii.gz", gt / "segm.nii.gz"
        )
        unc = json.loads((d / "uncertainty.json").read_text())[
            "global_latent_uncertainty"
        ]
        rec = {
            k: r[k]
            for k in (
                "subject_id",
                "baseline_uid",
                "target_uid",
                "history",
                "months",
                "dx_baseline",
                "sex",
                "mode",
                "m",
                "network_dx",
                "case_seed",
            )
        }
        rec.update(
            batch_name=tag,
            uncertainty=unc,
            seconds=meta["runtime_seconds"],
            pred_sha=digest(d / "prediction.nii.gz"),
            gt_sha=digest(gt / "normalized.nii.gz"),
            seg_sha=digest(s),
            **metrics,
            **{"copy_" + k: v for k, v in same.items()},
        )
        records.append(rec)
        if i < 3:
            panel(out / ("qc_" + str(i + 1) + ".png"), start, pred, target)
        table(out / "partial.csv", records)
        print("EVAL", i + 1, "/", len(files), metrics, flush=True)
    (out / "partial.csv").replace(out / "metrics.csv")
    dump(
        out / "metrics_done.json",
        dict(
            sha256=digest(out / "metrics.csv"), config=digest(manifest), n=len(records)
        ),
    )
    print("EVAL_COMPLETE", len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ["work", "run", "out", "segpython"]:
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--backend", choices=["torch", "tensorflow"], default="torch")
    parser.add_argument("--threads", type=int, default=2)
    evaluate(parser.parse_args())
