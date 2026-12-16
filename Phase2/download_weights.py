#!/usr/bin/env python3
"""Download the four official README assets; never accept sign-in HTML as weights."""
import argparse, concurrent.futures, hashlib, json, shutil, tempfile, urllib.request, zipfile
from pathlib import Path

OFFICIAL = {
    'autoencoder.pth': 'https://studentiunict-my.sharepoint.com/:u:/g/personal/pgllml99h18c351e_studium_unict_it/EUxUFIQtkQ1EvBqojYA5BAYByIyHbttca5Mx1cU4bC6q3A?e=sCXSUA',
    'latentdiffusion.pth': 'https://studentiunict-my.sharepoint.com/:u:/g/personal/pgllml99h18c351e_studium_unict_it/EQT7KJTtfmRAguf8_utWeJIBUJPsRRgPZlt94s2vNbwVFw?e=IjHnx7',
    'controlnet.pth': 'https://studentiunict-my.sharepoint.com/:u:/g/personal/pgllml99h18c351e_studium_unict_it/EYtVvH47dFJJnH8gtwSMA-MB8c3pm4_Z9g5F_IG1OKxW9Q?e=CzvGT4',
    'dcm-aux.zip': 'https://studentiunict-my.sharepoint.com/:u:/g/personal/pgllml99h18c351e_studium_unict_it/EXJDQqLNCwBFkt2J6zg1kpwBS_1hAZoBfGy5AfcGOBZvHQ?e=Z05kOG',
}
JSON_NAMES = ('dcm_nc.json', 'dcm_mci.json', 'dcm_ad.json')


def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_file(p):
    with p.open('rb') as f:
        first = f.read(24)
    if p.suffix == '.zip':
        with zipfile.ZipFile(p) as z:
            for name in JSON_NAMES:
                candidates = [i for i in z.infolist() if Path(i.filename).name == name and not i.is_dir()]
                if len(candidates) != 1 or candidates[0].file_size > 32*1024*1024:
                    raise ValueError(f'Unexpected DCM archive: {name}')
                with z.open(candidates[0]) as f:
                    if not isinstance(json.load(f), dict):
                        raise ValueError(f'Invalid DCM JSON: {name}')
    elif p.stat().st_size < 1024 or not first.startswith((b'PK\x03\x04', b'\x80')):
        raise ValueError('Not a recognizable PyTorch checkpoint (format check only)')


def unpack_aux(p, models):
    with zipfile.ZipFile(p) as z:
        target = models/'dcm-aux'
        target.mkdir(exist_ok=True)
        for name in JSON_NAMES:
            info = next(i for i in z.infolist() if Path(i.filename).name == name and not i.is_dir())
            with z.open(info) as src, (target/name).open('wb') as dst:
                shutil.copyfileobj(src, dst)


def obtain(name, url, models):
    dst = models/name
    try:
        if name == 'dcm-aux.zip' and not dst.exists() and all((models/'dcm-aux'/n).is_file() for n in JSON_NAMES):
            for n in JSON_NAMES:
                assert isinstance(json.loads((models/'dcm-aux'/n).read_text()), dict)
            return {'file': name, 'status': 'existing_unpacked', 'sha256': {n: sha256(models/'dcm-aux'/n) for n in JSON_NAMES}}
        if dst.exists():
            check_file(dst)
            status = 'existing'
        else:
            req = urllib.request.Request(url+'&download=1', headers={'User-Agent':'Mozilla/5.0', 'Accept':'application/octet-stream,*/*'})
            with urllib.request.urlopen(req, timeout=20) as res, tempfile.TemporaryDirectory(dir=models) as tmp:
                ct = res.headers.get('Content-Type','').lower()
                head = res.read(4096)
                if 'text/html' in ct or head.lstrip().lower().startswith((b'<!doctype html',b'<html')):
                    sign_in = b'sign in' in head.lower() or 'login.microsoftonline.com' in res.geturl()
                    return {'file':name,'status':'blocked','http_status':res.status,'reason':'Microsoft sign-in HTML; authorized access required' if sign_in else 'HTML instead of binary file', 'content_type':ct}
                temp = Path(tmp)/name
                with temp.open('wb') as f:
                    f.write(head)
                    shutil.copyfileobj(res, f, length=1024*1024)
                check_file(temp)
                temp.replace(dst)
                status = 'downloaded'
        if name.endswith('.zip'):
            unpack_aux(dst, models)
        return {'file':name,'status':status,'bytes':dst.stat().st_size,'sha256':sha256(dst)}
    except Exception as e:
        return {'file':name,'status':'failed','reason':f'{type(e).__name__}: {e}'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,default=Path(__file__).with_name('models'))
    p.add_argument('--status',type=Path,default=Path(__file__).with_name('weight_download_status.json'))
    a=p.parse_args()
    a.models.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda x:obtain(*x,a.models),OFFICIAL.items()))
    a.status.parent.mkdir(parents=True,exist_ok=True)
    a.status.write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    if any(x['status'] in ('blocked','failed') for x in results):
        print('Download not complete. Use the official README links with authorized access; do not use unrelated checkpoint files.')
        return 2
    print('File format checked (not an author-provided integrity checksum). Model load is still required.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
