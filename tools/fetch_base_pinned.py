"""Download bundle/base/*.safetensors exactly as listed in bundle/base/SOURCE.txt (pinned revision URL) and check SHA-256.
usage: python tools/fetch_base_pinned.py BUNDLE_DIR"""
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

base = Path(sys.argv[1]) / "base"
entries = re.findall(r"^(\S+\.safetensors).*?\n.*?\n\s+url: (\S+)\n\s+sha256: ([0-9a-f]{64})",
                     (base / "SOURCE.txt").read_text(), flags=re.M)
for name, url, sha in entries:
    dst = base / name
    if not (dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == sha):
        print("downloading", name, flush=True)
        urllib.request.urlretrieve(url, dst)
    got = hashlib.sha256(dst.read_bytes()).hexdigest()
    if got != sha:
        sys.exit(f"SHA-256 mismatch for {name}: {got} != {sha}")
    print("OK", name, sha)
