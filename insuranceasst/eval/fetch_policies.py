"""
Check the sample policies in data/ before an evaluation run (used by CI). A file already in data/ with the right
SHA-256 is kept; otherwise it is downloaded from the URL in its environment variable (see eval/policies.json).

    python eval/fetch_policies.py            # from the insuranceasst/ folder

Exit codes: 0 all present and verified, 1 a download failed or a file doesn't match its hash, 2 a URL is not set.
"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "eval" / "policies.json").read_text(encoding="utf-8"))["policies"]
    DATA.mkdir(exist_ok=True)
    status = 0
    for p in manifest:
        dest = DATA / p["file"]
        if dest.is_file() and sha256(dest) == p["sha256"]:
            print(f"ok       {p['file']} (already present)")
            continue
        url = os.getenv(p["url_var"], "").strip()
        if not url:
            print(f"missing  {p['file']}: set {p['url_var']} to a URL serving this exact file")
            status = max(status, 2)
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "insurasst-ci"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
        except Exception as e:
            print(f"error    {p['file']}: download failed ({e.__class__.__name__})")
            return 1
        got = sha256(dest)
        if got != p["sha256"]:
            dest.unlink()
            print(f"error    {p['file']}: SHA-256 {got[:12]} does not match {p['sha256'][:12]} (different edition?)")
            return 1
        print(f"ok       {p['file']} (downloaded, hash verified)")
    return status


if __name__ == "__main__":
    sys.exit(main())
