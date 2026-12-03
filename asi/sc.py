"""SkillCorner API access for the ASI 2027 project. Credentials come from underdog/.env (never committed). Data stays in data/skillcorner/ (never committed)."""
import os, time
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "skillcorner")
BASE = "https://skillcorner.com/api/"


def auth():
    env = dict(l.strip().split("=", 1) for l in open(os.path.join(ROOT, ".env")) if "=" in l)
    return env["SKILLCORNER_USER"], env["SKILLCORNER_PASS"]


def get(path, params=None, stream=False, tries=6, timeout=180):
    """GET with retries and backoff; the API drops connections now and then."""
    for k in range(tries):
        try:
            r = requests.get(BASE + path, auth=auth(), params=params, timeout=timeout, stream=stream)
            if r.status_code == 200:
                return r
            if r.status_code in (401, 403, 404):
                raise RuntimeError(f"{path}: HTTP {r.status_code} {r.text[:200]}")
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{path}: failed after {tries} tries")


def download(path, dest, params=None, chunk=4 << 20):
    """Resumable ranged download: resolve the signed file URL, then fetch 4 MB ranges with short timeouts."""
    tmp = dest + ".part"
    done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    url = None; total = None; fails = 0
    while total is None or done < total:
        try:
            if url is None:
                r = requests.get(BASE + path, auth=auth(), params=params, timeout=(15, 60), allow_redirects=False)
                if r.status_code in (301, 302, 303, 307):
                    url = r.headers["Location"]
                elif r.status_code == 200:  # small file served directly
                    open(dest, "wb").write(r.content); return len(r.content)
                else:
                    raise RuntimeError(f"{path}: HTTP {r.status_code}")
            r = requests.get(url, headers={"Range": f"bytes={done}-{done + chunk - 1}"}, timeout=(15, 45))
            if r.status_code in (401, 403):  # signed URL expired
                url = None; continue
            if r.status_code not in (200, 206):
                raise requests.ConnectionError(str(r.status_code))
            total = int(r.headers.get("Content-Range", "/0").split("/")[1] or 0) or len(r.content)
            with open(tmp, "ab") as f:
                f.write(r.content)
            done += len(r.content); fails = 0
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            fails += 1
            if fails > 40:
                raise RuntimeError(f"download failed: {path}")
            time.sleep(min(30, 2 * fails))
    os.replace(tmp, dest)
    return done
