"""Extract raw regional counts from a verified BrLP LM TRAIN/VALID bundle.
No segmentation, resampling, fitting, or scaling is performed.
Label groups match src/brlp/const.py in LemuelPuglisi/BrLP.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

GROUPS = {
    "accumbens_area": (26, 58),
    "amygdala": (18, 54),
    "brain_stem": (16,),
    "caudate": (11, 50),
    "cerebellum_cortex": (8, 47),
    "cerebellum_white_matter": (7, 46),
    "cerebral_cortex": (3, 42),
    "cerebral_white_matter": (2, 41),
    "csf": (24,),
    "fourth_ventricle": (15,),
    "hippocampus": (17, 53),
    "inferior_lateral_ventricle": (5, 44),
    "lateral_ventricle": (4, 43),
    "pallidum": (13, 52),
    "putamen": (12, 51),
    "thalamus": (10, 49),
    "third_ventricle": (14,),
    "ventral_dc": (28, 60),
}
REGIONS = (
    "cerebral_cortex",
    "hippocampus",
    "amygdala",
    "cerebral_white_matter",
    "lateral_ventricle",
)
MNI = np.array([[-1, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]])


def extract(archive, output, expected_scans):
    rows_out = []
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate ZIP paths")
        sums = {}
        for line in z.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines():
            h, name = line.split("  ", 1)
            if name in sums or not re.fullmatch("[a-f0-9]{64}", h):
                raise ValueError("Invalid checksum list")
            sums[name] = h
        if set(sums) != set(names) - {"SHA256SUMS.txt"}:
            raise ValueError("Checksum inventory mismatch")

        def checked(name):
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != sums[name]:
                raise ValueError("SHA256 mismatch: " + name)
            return raw

        meta = json.loads(checked("bundle.json"))
        split = meta["split"]
        if split not in ("train", "valid"):
            raise ValueError("Only LM TRAIN/VALID bundles are allowed")
        rows = list(
            csv.DictReader(io.StringIO(checked("visits.csv").decode("utf-8-sig")))
        )
        uids = {r["image_uid"] for r in rows}
        subjects = {r["subject_id"] for r in rows}
        if (
            len(rows) != len(uids)
            or len(uids) != meta["scans"]
            or uids != set(meta["image_uids"])
            or len(subjects) != meta["subjects"]
        ):
            raise ValueError("Manifest/visits mismatch")
        if expected_scans is not None and len(rows) != expected_scans:
            raise ValueError("Unexpected scan count")
        if any(sum(r["subject_id"] == s for r in rows) != 2 for s in subjects):
            raise ValueError("LM plan requires two visits per subject")
        allowed = {0} | {k for group in GROUPS.values() for k in group}
        for i, r in enumerate(rows, 1):
            uid = r["image_uid"]
            if (r["split"], r["member"], r["round"]) != (
                split,
                meta["member"],
                meta["batch"],
            ) or not re.fullmatch(r"I[0-9]+", uid):
                raise ValueError("Invalid split/member/batch/uid")
            name = f"processed/{uid}/segm.nii.gz"
            im = nib.Nifti1Image.from_bytes(gzip.decompress(checked(name)))
            if im.shape != (182, 218, 182) or not np.allclose(
                im.affine, MNI, atol=1e-3
            ):
                raise ValueError("Unexpected geometry: " + uid)
            arr = np.asanyarray(im.dataobj)
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite labels: " + uid)
            labels, counts = np.unique(arr, return_counts=True)
            if not set(labels).issubset(allowed):
                raise ValueError("Unexpected labels: " + uid)
            lookup = dict(zip(labels.tolist(), counts.tolist()))
            head = sum(v for k, v in lookup.items() if k > 0)
            vol = abs(float(np.linalg.det(im.affine[:3, :3])))
            run = json.loads(checked(f"processed/{uid}/run.json"))
            if (
                head <= 0
                or run.get("mask_voxels") != head
                or run.get("image_uid") != uid
                or run.get("subject_id") != r["subject_id"]
            ):
                raise ValueError("Segmentation/record mismatch: " + uid)
            record = dict(
                r,
                head_size_voxels=head,
                voxel_volume_mm3=vol,
                segmented_volume_mm3=head * vol,
                segm_sha256=sums[name],
            )
            for group, codes in GROUPS.items():
                n = sum(lookup.get(k, 0) for k in codes)
                if group in REGIONS and n <= 0:
                    raise ValueError(
                        "Missing conditioning region: " + uid + " " + group
                    )
                record[group + "_voxels"] = n
                record[group + "_mm3"] = n * vol
                record[group + "_pct_nonzero"] = 100 * n / head
            if sum(record[g + "_voxels"] for g in GROUPS) != head:
                raise ValueError("Label sum mismatch")
            rows_out.append(record)
            print(f"VOLUMES_OK {i}/{len(rows)} {uid}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"LM_{split.upper()}_{meta['member']}{meta['batch']}"
    target = output / (prefix + "_volumes.csv")
    audit = output / (prefix + "_volumes_audit.json")
    if target.exists() or audit.exists():
        raise ValueError("Output already exists; choose a different --output folder")
    with target.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    report = {
        "status": "VOLUMES_COMPLETE",
        "split": split,
        "batch": meta["member"] + meta["batch"],
        "subjects": len(subjects),
        "scans": len(rows_out),
        "coarse_regions": len(GROUPS),
        "normalization": "none; raw counts, MNI-space mm3, percent of nonzero labels",
        "source_archive": archive.name,
        "source_checksum_manifest_sha256": hashlib.sha256(
            z_sums_bytes(archive)
        ).hexdigest(),
        "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    audit.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"VOLUMES_COMPLETE subjects {len(subjects)} scans {len(rows_out)} regions {len(GROUPS)}"
    )
    print("CSV:", target)
    print("AUDIT:", audit)


def z_sums_bytes(archive):
    with zipfile.ZipFile(archive) as z:
        return z.read("SHA256SUMS.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-scans", type=int)
    a = p.parse_args()
    extract(a.archive, a.output, a.expected_scans)
