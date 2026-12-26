"""Standard library. Load only the requested data, validate every read against the pinned manifests."""

import csv, hashlib, io, json, os, re, shutil, tarfile, time, urllib.request as web, urllib.parse as parse, zipfile
from pathlib import Path
from html.parser import HTMLParser

HF_REV = "c7ea9d42edcf8380ea668887d25fca5593abff0c"
HF = "https://huggingface.co/lemuelpuglisi/BrLP/resolve/" + HF_REV + "/ckpt-t1w-1p5mm/"
# Relative paths, byte sizes, SHA-256. The three JSON hashes are from the pinned files.
WEIGHTS = {
    "autoencoder.pth": (
        55126081,
        "218c4390e21fd0059a79d65936a22e21bd8a4bbbdeb76e9c973ff2b7b3cf5306",
    ),
    "controlnet.pth": (
        918744527,
        "93a00e35237416c4e50b95666d45ef4363d713e317da35d7f55965bbdd03130a",
    ),
    "latentdiffusion.pth": (
        2213014935,
        "c796763923f71e460899b5f9f41bec5941433a1d0fded2dc478e7217fb728fe7",
    ),
    "dcm-aux/dcm_ad.json": (
        2200,
        "4d5e0350a20e07cb1821c7f38df9fba592c762c8c69b414e91ead639b364dff5",
    ),
    "dcm-aux/dcm_mci.json": (
        2200,
        "019774777ed08a5b784d8db7f51ef8034384c1165dc5309510a8403cb0b2815d",
    ),
    "dcm-aux/dcm_nc.json": (
        2199,
        "e2d1a419922c0d710cc5ca4b6539bbae284990f17ac17fd1a683bbe4674ad5b5",
    ),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(table):
    return sha(json.dumps(table, sort_keys=True, separators=(",", ":")).encode())


def valid(path, spec):
    return path.is_file() and path.stat().st_size == spec[0] and digest(path) == spec[1]


ROOT = Path(__file__).resolve().parent
SS_SHA = "f190bfd742f450ef3ca2c9df9ed4d2e0232b3a74471da5e51b7770bacdf80c3e"
WEIGHTS["synthseg_2.0.h5"] = (53079152, SS_SHA)


def csvrows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


INV = {x["batch"]: x for x in csvrows(ROOT / "inventory.csv")}


def bundle(label):
    tag = "BrLP_ADNI_TEST_" + label
    if tag not in INV:
        raise ValueError("Unknown batch " + label)
    return tag


def need(test, msg):
    if not test:
        raise ValueError(msg)


def checked_file(p, spec):
    need(valid(p, spec), f"Incorrect size or SHA-256: {p}")
    return p


def locate(root, name):
    choices = [p for p in Path(root).rglob(name) if p.is_file()]
    need(
        len(choices) == 1,
        "Expected one " + name + " under " + str(root) + ", found " + str(len(choices)),
    )
    return choices[0]


def acquire(out, spec, fetch):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return checked_file(out, spec)
    tmp = out.with_suffix(out.suffix + ".partial")
    for attempt in range(3):
        try:
            fetch(tmp)
            checked_file(tmp, spec)
            tmp.replace(out)
            print("SHA256_OK", out.name, flush=True)
            return out
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(
                    "Could not fetch "
                    + out.name
                    + " . Attach the verified local copy. "
                    + type(e).__name__
                ) from None
            time.sleep(3 * (attempt + 1))


def fetch_url(url, tmp):
    with web.urlopen(url, timeout=240) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 2**20)


def synth(tmp):
    # Read just the model layer from the public pwesp/synthseg image. No Docker daemon required.
    # Only a named HDF5 file is read. No binary or script from the container is executed.
    name = "pwesp/synthseg"
    token_url = (
        "https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
        + name
        + ":pull"
    )
    with web.urlopen(token_url, timeout=90) as resp:
        token = json.load(resp)["token"]
    digest = "3e4876027b8a6ed4059af7c8a356447f090b105812d5bfd4b60664bf7e01db9f"
    url = "https://registry-1.docker.io/v2/" + name + "/blobs/sha256:" + digest
    # Avoid forwarding registry credentials on redirects to a CDN.
    request = web.Request(url)
    request.add_unredirected_header("Authorization", "Bearer " + token)
    with web.urlopen(request, timeout=200) as response:
        data = response.read()
    del token, request
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Invalid model layer")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        member = next(
            x for x in tar if x.isfile() and x.name.endswith("/synthseg_2.0.h5")
        )
        raw = tar.extractfile(member).read()
    if hashlib.sha256(raw).hexdigest() != SS_SHA:
        raise ValueError("Invalid SynthSeg model")
    tmp.write_bytes(raw)
    del data, raw


def weights(out, inputs):
    out = Path(out)
    for k, spec in WEIGHTS.items():

        def fetch(tmp):
            if k.startswith("dcm-aux/") and valid(ROOT / k, spec):
                shutil.copyfile(ROOT / k, tmp)
                return
            for f in Path(inputs).rglob(Path(k).name):
                if valid(f, spec):
                    shutil.copyfile(f, tmp)
                    return
            if k.endswith(".h5"):
                bundled = ROOT / "SynthSeg/models" / k
                if valid(bundled, spec):
                    shutil.copyfile(bundled, tmp)
                else:
                    synth(tmp)
            else:
                fetch_url(HF + k, tmp)

        acquire(out / k, spec, fetch)
    (out / "weights_ready.json").write_text(json.dumps(WEIGHTS, indent=2))


class Form(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}
        self.url = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form":
            self.url = a.get("action", "")
        if tag == "input" and "name" in a:
            self.fields[a["name"]] = a.get("value", "")


def drive(fid, tmp):
    op = web.build_opener(web.HTTPCookieProcessor())
    with op.open(
        "https://drive.google.com/uc?export=download&id=" + fid, timeout=180
    ) as r:
        if "text/html" not in r.headers.get("Content-Type", ""):
            with tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 2**20)
            return
        form = Form()
        form.feed(r.read(2**20).decode("utf-8", "replace"))
    u = parse.urlparse(form.url)
    need(
        u.scheme == "https"
        and u.hostname in ("drive.usercontent.google.com", "drive.google.com")
        and form.fields.get("id") == fid,
        "Permission or quota issue",
    )
    with (
        op.open(form.url + "?" + parse.urlencode(form.fields), timeout=240) as r,
        tmp.open("wb") as f,
    ):
        shutil.copyfileobj(r, f, 2**20)


def stage(tag, out, inputs, online=True):
    row = INV[tag]
    spec = int(row["size"]), row["sha256"]

    def fetch(tmp):
        for suffix in (".bin", ".zip"):
            for f in Path(inputs).rglob(tag + suffix):
                checked_file(f, spec)
                shutil.copyfile(f, tmp)
                return
        need(online, "No attached archive")
        drive(row["id"], tmp)

    return acquire(Path(out) / (tag + ".bin"), spec, fetch)


def prepare(label, source, out, mode="eval"):
    tag = bundle(label)
    row = INV[tag]
    src = checked_file(Path(source), (int(row["size"]), row["sha256"]))
    base = ROOT / "manifests" / tag
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    selected = csvrows(base / "visits.csv")
    use = (
        {r["image_uid"] for r in selected}
        if mode == "eval"
        else {
            uid
            for t in csvrows(ROOT / "targets.csv")
            if t["batch"] == tag and t["mode"] == mode
            for uid in t["history"].split(",")
        }
    )
    need(use, "Empty selection")
    sums = {
        k: h
        for h, k in (
            l.split("  ", 1)
            for l in (base / "SHA256SUMS.txt")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        )
    }
    with zipfile.ZipFile(src) as z:
        need(
            len(set(z.namelist())) == len(z.namelist())
            and set(z.namelist()) == set(sums) | {"SHA256SUMS.txt"},
            "Unexpected ZIP layout",
        )

        def extract(k):
            dest = out / k
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists() and digest(dest) == sums[k]:
                return
            b = z.read(k)
            need(sha(b) == sums[k], k + " checksum")
            dest.write_bytes(b)

        extract("visits.csv")
        for uid in sorted(use):
            need(re.fullmatch(r"I[0-9]+", uid), "UID syntax")
            for f in ("normalized.nii.gz", "segm.nii.gz", "run.json"):
                extract("processed/" + uid + "/" + f)
    print("BATCH_OK", label, mode, "images extracted", len(use), "of", len(selected))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["weights", "test", "verify"])
    parser.add_argument("--input", type=Path, default=Path("local"))
    parser.add_argument("--out", type=Path, default=Path("ready"))
    parser.add_argument("--batches", nargs="+", default=["C01"])
    a = parser.parse_args()
    if a.action == "weights":
        weights(a.out, a.input)
    else:
        for label in a.batches:
            stage(bundle(label), a.out, a.input, a.action == "test")
