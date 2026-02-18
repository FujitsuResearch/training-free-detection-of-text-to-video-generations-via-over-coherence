import os
import logging
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
from datasets import load_dataset
import argparse
import cv2
import math


TIMEOUT = (10, 120)


def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def make_session():
    s = requests.Session()
    s.headers.update({"User-Agent": "civitai-mp4-downloader/1.0"})

    retry = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods={"GET"},
        raise_on_status=False,  # let us handle final status with raise_for_status
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def download(session: requests.Session, url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    bytes_written = 0
    with session.get(url, stream=True, timeout=TIMEOUT) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    f.write(chunk)
                    bytes_written += len(chunk)

    os.replace(tmp, dest)
    return bytes_written


def load_vf_real_train(video_col: str = "video link") -> pd.DataFrame:
    ds = load_dataset("TIGER-Lab/VideoFeedback", name="real", split="train")
    if video_col not in ds.column_names:
        raise KeyError(f"VF: '{video_col}' not found. Available: {ds.column_names}")

    df = ds.select_columns(['id',video_col]).to_pandas()
    df = df.rename(columns={video_col: "url"})
    df.insert(0, "model", "vf_real_train")    # keep your dest naming logic
    return df


def fps_with_cv2(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return float("nan")

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 and not math.isnan(fps) else float("nan")


def main():
    setup_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)
    log = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Download benchmark videos")
    parser.add_argument("benchmark", choices=["ng", "vf"], help="Which benchmark to prepare: ng or vf")
    args = parser.parse_args()

    s = make_session()
    cwd = Path.cwd()

    if args.benchmark == "ng":
        in_csv = cwd / "benchmark_data" / "civitai_ng_model_video_urls.csv"
        save_dir = cwd / "benchmark_data" / "civitai_ng_videos"
        out_csv = cwd / "benchmark_data" / "ng_benchmark.csv"

        save_dir.mkdir(parents=True, exist_ok=True)

        cn_urls = pd.read_csv(in_csv)
        log.info("Loaded %d rows from %s", len(cn_urls), in_csv)

        rows = []
        failed = 0
        total = len(cn_urls)

        for i, row in enumerate(cn_urls.itertuples(index=False), start=1):
            video_id = str(row.video_id)
            dest = save_dir / f"{row.model}_{video_id}.mp4"
            if i == 1 or i % 25 == 0 or i == total:
                log.info("Progress: %d/%d (failed=%d)", i, total, failed)

            try:
                if dest.exists() and dest.stat().st_size > 0:
                    log.info("[%s] Already exists, skipping", video_id)
                else:
                    download(s, row.url, dest)

                rows.append(
                    {
                        "video_path": str(dest),
                        "benchmark": "ng",
                        "label": 1,
                        "model": row.model,
                        "fps": row.fps,  # keep your existing csv-provided fps
                    }
                )

            except requests.RequestException as e:
                failed += 1
                log.warning("[%s] Download failed: %s (url=%s)", video_id, e, row.url)
            except Exception as e:
                failed += 1
                log.exception("[%s] Unexpected error: %s", video_id, e)

        out_df = pd.DataFrame(rows)
        out_df.to_csv(out_csv, index=False)
        log.info("Wrote %d rows to %s (failed downloads=%d)", len(out_df), out_csv, failed)

    else:  # vf
        save_dir = cwd / "benchmark_data" / "vf_videos"
        out_csv = cwd / "benchmark_data" / "vf_benchmark.csv"
        save_dir.mkdir(parents=True, exist_ok=True)

        vf_urls = load_vf_real_train(video_col="video link")
        log.info("Loaded %d rows from HF: TIGER-Lab/VideoFeedback (real/train)", len(vf_urls))

        rows = []
        failed = 0
        total = len(vf_urls)

        for i, row in enumerate(vf_urls.itertuples(index=False), start=1):
            video_id = str(row.id)
            dest = save_dir / f"{row.model}_{video_id}.mp4"
            if i == 1 or i % 25 == 0 or i == total:
                log.info("Progress: %d/%d (failed=%d)", i, total, failed)

            try:
                if dest.exists() and dest.stat().st_size > 0:
                    log.info("[%s] Already exists, skipping", video_id)
                else:
                    download(s, row.url, dest)

                rows.append(
                    {
                        "video_path": str(dest),
                        "benchmark": "vf",
                        "label": 0,
                        "model": row.model,
                        "fps": fps_with_cv2(dest),
                    }
                )

            except requests.RequestException as e:
                failed += 1
                log.warning("[%s] Download failed: %s (url=%s)", video_id, e, row.url)
            except Exception as e:
                failed += 1
                log.exception("[%s] Unexpected error: %s", video_id, e)

        out_df = pd.DataFrame(rows)
        out_df.to_csv(out_csv, index=False)
        log.info("Wrote %d rows to %s (failed downloads=%d)", len(out_df), out_csv, failed)


if __name__ == "__main__":
    main()
