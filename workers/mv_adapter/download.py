"""Fetch only the locked I2MV components. Resume partial files and verify before use."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import time
from pathlib import Path

LOCK = json.loads(Path(__file__).with_name("weights.lock.json").read_bytes())


def valid(file, spec):
    if not file.is_file() or file.stat().st_size != spec["size"]:
        return False
    if "sha256" in spec:
        digest, expected = hashlib.sha256(), spec["sha256"]
    else:
        header = f"blob {spec['size']}".encode() + bytes(1)
        digest, expected = hashlib.sha1(header), spec["git_blob"]
    with file.open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            digest.update(data)
    return digest.hexdigest() == expected


def fetch(root, key, name):
    source = LOCK[key]
    spec = source["files"][name]
    dest = root / key / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if valid(dest, spec):
        return
    part = dest.with_name(dest.name + ".download")
    url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
    for attempt in range(6):
        start = part.stat().st_size if part.exists() else 0
        if start >= spec["size"] and not valid(part, spec):
            start = 0
        if start != spec["size"]:
            cmd = ["curl", "--silent", "--show-error", "--fail", "--location",
                   "--proto", "=https", "--connect-timeout", "25", "--speed-limit", "1024",
                   "--speed-time", "75", "--output", str(part)]
            if start:
                cmd.extend(["--continue-at", "-"])
            code = subprocess.run(cmd + [url]).returncode
            if code:
                print("Retry", name, code, flush=True)
        if valid(part, spec):
            part.replace(dest)
            print("Verified", key, name, spec["size"], flush=True)
            return
        print("Length/hash mismatch", key, name, part.stat().st_size if part.exists() else 0, flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(f"Cannot verify {name}")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("--beta", action="store_true", help="Also download the four-direction beta weights.")
    args = arg.parse_args()
    entries = [(k, n) for k, s in LOCK.items() for n in s["files"] if args.beta or "_beta" not in n]
    entries.sort(key=lambda i: LOCK[i[0]]["files"][i[1]]["size"], reverse=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, args.root, key, name) for key, name in entries]
        for future in concurrent.futures.as_completed(futures):
            future.result()
