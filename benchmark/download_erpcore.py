"""Download multi-subject BIDS raw data from ERP CORE (Kappenman et al., 2021) on OSF."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path

OSF_NODES = {
    "P3": "etdkz",
    "N2pc": "yefrq",
    "N170": "pfde9",
    "ERN": "q6gwp",
    "MMN": "5q4xs",
    "N400": "29xpq",
}

DEFAULT_DATA_ROOT = Path(os.environ.get("EEGF_DATA_ROOT", "/Users/fulkanjou/EEGFound/data/erp_core"))


def osf_list_all(url: str, retries: int = 3) -> list[dict]:
    items: list[dict] = []
    next_url: str | None = url
    while next_url:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(next_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2.0 * (attempt + 1))
        items.extend(payload.get("data", []))
        next_url = payload.get("links", {}).get("next")
    return items


def download_file(url: str, dest: Path, expected_size: int | None = None, retries: int = 8) -> tuple[Path, int, float]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_size is None or dest.stat().st_size == expected_size:
            return dest, dest.stat().st_size, 0.0
    t0 = time.perf_counter()
    for attempt in range(retries):
        tmp = dest.with_suffix(dest.suffix + f".part.{attempt}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if expected_size is not None and tmp.stat().st_size != expected_size:
                raise IOError(f"Short read: got {tmp.stat().st_size}, expected {expected_size}")
            tmp.rename(dest)
            dt = time.perf_counter() - t0
            return dest, dest.stat().st_size, dt
        except Exception as e:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries - 1:
                raise
            wait_s = (8.0 if "429" in str(e) else 2.5) * (attempt + 1)
            print(f"  [retry {attempt+1}] {dest.name}: {e} (sleep {wait_s:.0f}s)")
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {dest}")


def download_task(
    task: str,
    subjects: list[int],
    data_root: Path = DEFAULT_DATA_ROOT,
    max_workers: int = 8,
) -> Path:
    node = OSF_NODES[task]
    task_dir = data_root / task
    task_dir.mkdir(parents=True, exist_ok=True)

    root = osf_list_all(f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/")
    bids_folder = [x for x in root if "BIDS" in x["attributes"]["name"]][0]
    bids_items = osf_list_all(bids_folder["relationships"]["files"]["links"]["related"]["href"])

    jobs: list[tuple[str, Path, int | None]] = []
    for item in bids_items:
        if item["attributes"]["kind"] == "file":
            fname = item["attributes"]["name"]
            dest = task_dir / fname
            if not dest.exists():
                jobs.append((item["links"]["download"], dest, item["attributes"].get("size")))

    sub_map = {
        x["attributes"]["name"]: x
        for x in bids_items
        if x["attributes"]["kind"] == "folder" and x["attributes"]["name"].startswith("sub-")
    }

    def list_subject(sub_num: int) -> list[tuple[str, Path, int | None]]:
        sub_name = f"sub-{sub_num:03d}"
        if sub_name not in sub_map:
            print(f"[WARN] {task}: {sub_name} not found on OSF")
            return []
        sub_dir = task_dir / sub_name / "eeg"
        if (
            (sub_dir / f"{sub_name}_task-{task}_eeg.fdt").exists()
            and (sub_dir / f"{sub_name}_task-{task}_eeg.set").exists()
            and (sub_dir / f"{sub_name}_task-{task}_events.tsv").exists()
        ):
            return []
        sub_children = osf_list_all(
            sub_map[sub_name]["relationships"]["files"]["links"]["related"]["href"]
        )
        eeg_folders = [x for x in sub_children if x["attributes"]["name"] == "eeg"]
        if not eeg_folders:
            return []
        eeg_files = osf_list_all(
            eeg_folders[0]["relationships"]["files"]["links"]["related"]["href"]
        )
        out = []
        for ef in eeg_files:
            if ef["attributes"]["kind"] == "file":
                fname = ef["attributes"]["name"]
                if not fname.endswith(("_eeg.fdt", "_eeg.set", "_events.tsv")):
                    continue
                out.append(
                    (ef["links"]["download"], sub_dir / fname, ef["attributes"].get("size"))
                )
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(list_subject, subjects):
            jobs.extend(res)

    if not jobs:
        print(f"[{task}] All requested {len(subjects)} subjects already cached in {task_dir}")
        return task_dir

    # Prioritize larger .fdt/.set files first so workers stay balanced
    jobs.sort(key=lambda j: j[2] or 0, reverse=True)
    total_expected = sum(j[2] or 0 for j in jobs)
    print(f"[{task}] Downloading {len(jobs)} files ({total_expected/1e6:.1f} MB) for {len(subjects)} subjects with {max_workers} workers...")
    t0 = time.perf_counter()
    done_bytes = 0
    done_big = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(download_file, url, dest, sz) for url, dest, sz in jobs]
        for fut in concurrent.futures.as_completed(futs):
            dest, nbytes, dt = fut.result()
            done_bytes += nbytes
            if nbytes > 10_000_000:
                done_big += 1
                print(
                    f"  [{task}] {dest.name} ({nbytes/1e6:.1f} MB in {dt:.1f}s) | cumulative {done_bytes/1e6:.0f}/{total_expected/1e6:.0f} MB"
                )
    print(
        f"[{task}] Done: {done_bytes/1e6:.1f} MB total in {time.perf_counter()-t0:.1f}s"
    )
    return task_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["P3"], choices=list(OSF_NODES))
    parser.add_argument("--subjects", nargs="+", type=int, default=[1])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    for task in args.tasks:
        download_task(task, args.subjects, data_root=args.data_root, max_workers=args.workers)


if __name__ == "__main__":
    main()
