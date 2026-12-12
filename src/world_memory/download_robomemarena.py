"""Download verified complete trajectories from RoboMemArena's public ModelScope release."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path

from .identity import atomic_json, sha256

CATEGORIES = ("Sequence", "Occlusion", "Transferring", "Counting")
ENDPOINT = "https://modelscope.cn/api/v1/datasets/"


def inventory(category):
    import requests

    repo = "haodong123/RoboMemArena-Multi-Object-" + category
    with requests.Session() as session:
        response = session.get(ENDPOINT + repo, timeout=60)
        response.raise_for_status()
        identifier = response.json()["Data"]["Id"]
        entries, page = [], 1
        while True:
            response = session.get(
                f"{ENDPOINT}{identifier}/repo/tree",
                params={
                    "Revision": "master",
                    "Root": "/",
                    "Recursive": "True",
                    "PageNumber": page,
                    "PageSize": 100,
                },
                timeout=60,
            )
            response.raise_for_status()
            value = response.json()
            if value.get("Code") != 200:
                raise RuntimeError("ModelScope dataset listing failed")
            files = value["Data"]["Files"]
            entries.extend(files)
            if len(entries) >= value["Data"]["TotalCount"]:
                break
            if not files:
                raise RuntimeError("Incomplete ModelScope dataset listing")
            page += 1
    selected = [
        f
        for f in entries
        if f["Type"] == "blob" and "/full_trajectory/" in f["Path"] and f["Path"].endswith(".hdf5")
    ]
    return {"repo": repo, "files": selected}


def _download(root, repository, entry):
    import requests

    path = Path(entry["Path"])
    if (
        path.is_absolute()
        or ".." in path.parts
        or not re.search(r"/full_trajectory/[^/]+_seed\d+_task\d+\.hdf5$", str(path))
    ):
        raise ValueError("Unexpected trajectory path")
    path = root / path
    size, checksum = int(entry["Size"]), entry["Sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Official file identity is missing")
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = root / ".receipts" / (checksum + ".json")
    if path.is_file() and path.stat().st_size == size:
        if receipt.is_file() and json.loads(receipt.read_text()).get("path") == str(path):
            return str(path)
        if sha256(path) == checksum:
            atomic_json(receipt, {"path": str(path), "size": size, "sha256": checksum})
            return str(path)
    for attempt in range(5):
        try:
            import hashlib

            digest, count = hashlib.sha256(), 0
            partial = path.with_suffix(path.suffix + ".part")
            with requests.get(
                ENDPOINT + repository + "/repo",
                params={"Source": "SDK", "Revision": "master", "FilePath": entry["Path"]},
                stream=True,
                timeout=(30, 90),
            ) as response:
                response.raise_for_status()
                with partial.open("wb") as output:
                    for block in response.iter_content(4 * 1024 * 1024):
                        output.write(block)
                        digest.update(block)
                        count += len(block)
            if count != size or digest.hexdigest() != checksum:
                raise ValueError(f"Official file checksum differs: {entry['Path']}")
            partial.replace(path)
            atomic_json(receipt, {"path": str(path), "size": size, "sha256": checksum})
            return str(path)
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Download did not complete")


def download(root, repository, entry):
    import fcntl

    checksum = entry["Sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Official file identity is missing")
    lock = root / ".download_locks" / checksum
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        return _download(root, repository, entry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "download_inventory.json"
    if manifest.is_file():
        records = json.loads(manifest.read_text())
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(inventory, CATEGORIES))
        atomic_json(manifest, records)
    jobs = [(r["repo"], entry) for r in records for entry in r["files"]]
    print(json.dumps({"files": len(jobs), "bytes": sum(j[1]["Size"] for j in jobs)}), flush=True)
    if args.plan:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, _ in enumerate(pool.map(lambda job: download(root, *job), jobs), 1):
            if index % 10 == 0:
                print(json.dumps({"completed": index, "total": len(jobs)}), flush=True)
    atomic_json(
        root / "download_complete.json", {"files": len(jobs), "inventory_sha256": sha256(manifest)}
    )


if __name__ == "__main__":
    main()
