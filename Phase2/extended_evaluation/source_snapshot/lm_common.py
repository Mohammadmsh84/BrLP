"""Data and inference contract for the two-visit ADNI BrLP LM reconstruction."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

REG = (
    "cerebral_cortex",
    "hippocampus",
    "amygdala",
    "cerebral_white_matter",
    "lateral_ventricle",
)
FEATURES = ("age_A_years", "age_B_years", "diagnosis_code", "sex_code") + tuple(
    "A_" + r + "_voxels" for r in REG
)
BASE_MINMAX = dict(
    zip(
        REG,
        [
            [370876, 744801],
            [5006, 13955],
            [1462, 5828],
            [323328, 696723],
            [10404, 191374],
        ],
    )
)
META_DIGEST = "abf00bdae1a41ac12ac2e04888744e89177a8459b49ddd4d2b16ce9da1a41ac2"
VERSION = "brlp-huber-adni-v1"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        check(
            r.fieldnames and len(set(r.fieldnames)) == len(r.fieldnames),
            f"Invalid CSV header: {path}",
        )
        rows = list(r)
        check(
            rows and all(None not in t and None not in t.values() for t in rows),
            f"Malformed CSV: {path}",
        )
        return rows


def table(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def integer(x):
    a = float(x)
    check(np.isfinite(a) and a.is_integer(), f"Expected integer, got {x}")
    return int(a)


def key(r):
    return "|".join(
        [r["image_uid"], r["subject_id"], r["split"]]
        + [
            str(integer(r[c]))
            for c in ("age", "months_to_screening", "sex", "diagnosis")
        ]
    )


def reference(path):
    rows = read_csv(path)
    h = hashlib.sha256(("\n".join(sorted(key(r) for r in rows))).encode()).hexdigest()
    check(
        h == META_DIGEST,
        "Reference differs from the original 9,266-row ADNI CSV. Use the original file, not a subset.",
    )
    ref = {r["image_uid"]: r for r in rows}
    check(len(ref) == len(rows), "Duplicate reference UID")
    return ref


def validate_metadata(r, ref):
    uid = r["image_uid"]
    check(
        uid in ref and key(r) == key(ref[uid]), f"Unknown UID or wrong metadata: {uid}"
    )
    check(
        re.fullmatch(r"I\d+", uid) and re.fullmatch(r"[A-Za-z0-9_]+", r["subject_id"]),
        "Unsafe ID",
    )
    check(
        integer(r["sex"]) in (1, 2) and integer(r["diagnosis"]) in (1, 2, 3),
        "Unexpected raw coding",
    )


def limits(config=None):
    if config:
        import yaml

        v = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["minmax_params"]
    else:
        v = BASE_MINMAX
    lim = np.array([v[r] for r in REG], dtype=float)
    check(
        lim.shape == (5, 2)
        and np.isfinite(lim).all()
        and (lim[:, 1] > lim[:, 0]).all(),
        "Invalid minmax_params",
    )
    return lim


def make_pair(a, b, dx_policy):
    check(
        a["subject_id"] == b["subject_id"]
        and a["split"] == b["split"]
        and integer(a["sex"]) == integer(b["sex"]),
        "Mixed subject/split/sex",
    )
    gap = integer(b["months_to_screening"]) - integer(a["months_to_screening"])
    age = integer(a["age"])
    check(gap > 0 and 0 < age < age + gap / 12 < 120, "Invalid temporal ordering")
    check(dx_policy in ("baseline", "target"), "Invalid diagnosis policy")
    dx = integer((a if dx_policy == "baseline" else b)["diagnosis"])
    return {
        "subject_id": a["subject_id"],
        "baseline_uid": a["image_uid"],
        "target_uid": b["image_uid"],
        "split": a["split"],
        "baseline_age": age,
        "target_age": age + gap / 12,
        "months": gap,
        "sex": integer(a["sex"]),
        "dx_baseline": integer(a["diagnosis"]),
        "dx_used": dx,
        "dx_policy": dx_policy,
    }


def features(pair, counts):
    return np.array(
        [pair[k] for k in ("baseline_age", "target_age", "dx_used", "sex")]
        + list(counts),
        dtype=float,
    )


def predict(model, x):
    check(
        model["format"] == VERSION
        and model["regions"] == list(REG)
        and model["features"] == list(FEATURES),
        "Wrong LM format",
    )
    a = np.asarray(x, dtype=float)
    w = np.array(model["raw_coef"])
    b = np.array(model["raw_intercept"])
    check(
        a.shape[-1] == 9 and w.shape == (5, 9) and b.shape == (5,),
        "LM dimension mismatch",
    )
    y = a @ w.T + b
    check(np.isfinite(y).all(), "Non-finite prediction")
    return y
