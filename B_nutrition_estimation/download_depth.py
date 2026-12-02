"""Download Nutrition5k overhead depth images (depth_raw.png) for the training and development dishes only.

Usage:
    python B_nutrition_estimation/download_depth.py [--workers 8]

Saved next to the colour photos: <data-root>/imagery/realsense_overhead/<dish_id>/depth_raw.png (about 190 KB each,
about 0.5 GB for 2,673 dishes). Existing valid files are skipped, so the script can be rerun. The test split is
not downloaded, so it cannot be used by accident; depth for test dishes would be downloaded only for a final,
single evaluation.
"""

import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import load_split

URL = ("https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
       "imagery/realsense_overhead/{}/depth_raw.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def valid(path):
    return path.exists() and path.stat().st_size > 1000 and path.read_bytes()[:8] == PNG_SIGNATURE


def download(dish_id, out_dir, retries=3):
    out = out_dir / dish_id / "depth_raw.png"
    if valid(out):
        return dish_id, "skipped"
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(URL.format(dish_id), timeout=60) as response:
                data = response.read()
            if data[:8] != PNG_SIGNATURE:
                raise ValueError("not a PNG")
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(out)
            return dish_id, "downloaded"
        except Exception as error:  # network hiccups: retry
            if attempt == retries - 1:
                return dish_id, f"failed: {error}"
            time.sleep(2 * (attempt + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=str(REPO_ROOT.parent / "data" / "nutrition5k"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    ids = load_split(REPO_ROOT / "data" / "splits" / "train.csv")[0] + load_split(REPO_ROOT / "data" / "splits" / "dev.csv")[0]
    out_dir = Path(args.data_root) / "imagery" / "realsense_overhead"
    counts, failed = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, future in enumerate(as_completed(pool.submit(download, d, out_dir) for d in ids), 1):
            dish_id, status = future.result()
            key = status.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            if key == "failed":
                failed.append(f"{dish_id} {status}")
            if n % 250 == 0 or n == len(ids):
                print(f"{n}/{len(ids)} {counts}", flush=True)
    for line in failed:
        print(line)


if __name__ == "__main__":
    main()
