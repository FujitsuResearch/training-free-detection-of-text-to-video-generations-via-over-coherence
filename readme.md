# Official WACV'26 Implementation

This repository contains the official implementation of our WACV'26 paper:
**"Training-free Detection of Text-to-video Generations via Over-coherence."**

## Setup

Create a Python environment and install dependencies:
```
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Prepare data
Our evaluation protocol requires a CSV with the following columns:
- `video_path`: absolute or relative path to each video file
- `benchmark`: data source name (e.g., `ng`, `vf`)
- `label`: `1` for generated, `0` for real
- `fps`: original frame rate of the video
- `model`: generator/model name (in case of generated video)

## Data preparation example: Downloading Generated Videos from Civitai

### `benchmark_from_links.py`

This script downloads videos and constructs benchmark CSV files used in our experiments.
It supports **two benchmarks**:

- **`ng`** — Civitai-generated videos (Negative Generation benchmark)
- **`vf`** — VideoFeedback videos (Hugging Face dataset)

### Input
### `ng` benchmark
The script uses the following file:

- `benchmark_data/civitai_ng_model_video_urls.csv`

This CSV contains **links to Civitai-generated videos used in our paper**, together with their metadata (model name, video id, FPS, etc.).

### `vf` benchmark
The script downloads videos directly from the Hugging Face dataset:

- Dataset: `TIGER-Lab/VideoFeedback`
- Configuration: `real`
- Split: `train`

The dataset is fetched programmatically; no local input file is required.

---

### What the script does
### For `ng`
- Reads `benchmark_data/civitai_ng_model_video_urls.csv`
- Downloads each video from Civitai (generated videos) to: benchmark_data/civitai_ng_videos/{model}_{video_id}.mp4
- Writes `benchmark_data/ng_benchmark.csv` containing:
- `video_path` — local path to the downloaded MP4
- `benchmark` — `"ng"`
- `label` — `1`
- `model`
- `fps` (taken from the input CSV)

### For `vf`
- Downloads real videos from Hugging Face (`VideoFeedback`, `real/train`)
- Saves them to: benchmark_data/vf_videos/{model}_{id}.mp4
- Writes `benchmark_data/vf_benchmark.csv` containing:
- `video_path` — local path to the downloaded MP4
- `benchmark` — `"vf"`
- `label` — `1`
- `model`
- `fps`

After running the two downloads, the csvs of both real (vf) and generated (ng) data can be joined with
```
python -c "import pandas as p; p.concat([p.read_csv('benchmark_data/ng_benchmark.csv'), p.read_csv('benchmark_data/vf_benchmark.csv')], ignore_index=True).to_csv('benchmark_data/ng_vf_benchmark.csv', index=False)"
```

## How to run
From the repository root, run:

### Civitai
```bash
python benchmark_from_links.py ng
```

### VideoFeedback
```bash
python benchmark_from_links.py vf
```
The script is resumable: already-downloaded videos will be skipped on subsequent runs.
## Run
The command below evaluates our proposed criteria on the created benchmark. Note it first down-samples 8 fps (5% tolerance) to avoid fps-related biased results.
```
python run_criteria_all.py   --benchmark benchmark_data/ng_vf_benchmark.csv   --outdir results   --outfile our_criterion_ng_vf_results.csv   --required-fps 8   --fps-ratio-tol 0.05   --perturb-ms 0   --max-frames 16 --compute-clip
```

Outputs are written to:
```
results/our_criterion_results.csv
```

## Visualize with boxplots

Plot from the results CSV (`results/our_criterion_results.csv`). Groups are inferred
from your benchmark (model names + a "VF Real" group).

```
python plot_results_boxplot.py --csv results/our_criterion_results_ng_vf.csv --out results/boxplot.png
```


The figure below is the output you would get after running the boxplot
visualization command on the evaluation results.

![Over-coherence boxplot output](results/boxplot.png)
