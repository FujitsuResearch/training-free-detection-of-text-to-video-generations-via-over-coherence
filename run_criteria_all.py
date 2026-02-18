#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from subdiag_criteria import (
    video_to_criterion,
    video_to_criterion_perturbed,  # returns subdiag_1_switch
)

# ---------------------------
# Parsing / small helpers
# ---------------------------
def parse_list(s, cast=float):
    out = []
    for tok in str(s).split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(cast(tok))
    return out

def parse_sources(arg: str, allowed_from_df: set, default_csv: str) -> set:
    """
    Parse a comma list or 'all' into a lowercased set. If empty, fall back to default_csv list.
    """
    if arg is None:
        arg = default_csv
    toks = [t.strip().lower() for t in str(arg).split(",") if t.strip()]
    if not toks:
        toks = [t.strip().lower() for t in default_csv.split(",") if t.strip()]
    if len(toks) == 1 and toks[0] == "all":
        return set(allowed_from_df)
    return set(toks)

# ---------------------------
# FPS / stride helpers
# ---------------------------
def _stride_and_eff(orig_fps: float, required_fps: float):
    """Return (downsample_stride, effective_fps)."""
    stride = max(1, int(round(float(orig_fps) / float(required_fps))))
    eff = float(orig_fps) / float(stride)
    return stride, eff

# ---------------------------
# Vectorized worklist builders
# ---------------------------
def _expand_by_required_fps(df: pd.DataFrame, req_fps_list: list) -> pd.DataFrame:
    """Cartesian-expand df over required_fps values and compute stride/effective_fps."""
    frames = []
    base = df.copy()
    base["fps"] = base["fps"].astype(float)
    for r in req_fps_list:
        r = float(r)
        d = base.copy()
        d["required_fps"] = r
        stride = np.maximum(1, np.rint(d["fps"] / r).astype(int))
        d["stride"] = stride
        d["effective_fps"] = d["fps"] / stride
        frames.append(d)
    if not frames:
        return base.head(0)
    return pd.concat(frames, ignore_index=True)

def _apply_fps_ratio_tol(df_pairs: pd.DataFrame, ratio_tol: float) -> pd.DataFrame:
    """
    Rule #2 (vectorized): keep pairs with eff_fps within ±ratio_tol of required_fps.
    If ratio_tol is huge (e.g., >=100), skip (treat as disabled).
    """
    if ratio_tol >= 100:
        return df_pairs.copy()
    lo = df_pairs["required_fps"] * (1.0 - ratio_tol)
    hi = df_pairs["required_fps"] * (1.0 + ratio_tol)
    m = (df_pairs["effective_fps"] >= lo) & (df_pairs["effective_fps"] <= hi)
    return df_pairs[m].copy()

def _cap_reals_per_reqfps(df_pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Rule #3 (vectorized-ish): for each required_fps, cap #unique real videos to #gen videos
    present in that req_fps window. If gen count is 0 => drop all reals for that req_fps.
    """
    out = []
    df_pairs = df_pairs.reset_index(drop=True)
    for r, g in df_pairs.groupby("required_fps", sort=False):
        gens = g[g["label"] == 1]
        cap = int(gens["video_path"].astype(str).nunique())
        if cap <= 0:
            # Keep gens (0 or more), drop all reals
            out.append(gens)
            continue
        reals = g[g["label"] == 0]
        # unique real videos by path, keep first occurrence (stable)
        reals_keep = reals[~reals["video_path"].astype(str).duplicated(keep="first")].head(cap)
        out.append(pd.concat([gens, reals_keep], ignore_index=True))
    if not out:
        return df_pairs.head(0)
    return pd.concat(out, ignore_index=True)




def _print_breakdown(tag: str, df_pairs: pd.DataFrame):
    if df_pairs.empty:
        print(f"{tag}: 0 rows")
        return
    cols = ["required_fps", "label", "benchmark"]
    br = (df_pairs
          .groupby(cols)
          .size().rename("n").reset_index()
          .sort_values(cols))
    print(f"{tag}: {len(df_pairs)} video×fps rows")
    print(br.to_string(index=False))

# ---------------------------
# Rule #1 precomputation (vectorized)
# ---------------------------
def _rule1_skip_masks_by_ms(pairs: pd.DataFrame, window_ms_list: list):
    """
    For each window_ms in window_ms_list, compute a boolean skip mask aligned with `pairs`:
      skip = (max(1, round(fps * window_ms / 1000)) < stride)
    Returns:
      - skip_by_ms: {ms_float: np.ndarray of bool, shape=(len(pairs),)}
      - summary_df: rows with totals per ms and per required_fps.
    """
    if pairs.empty:
        return {}, pd.DataFrame(columns=[
            "ms", "required_fps", "pairs_total", "pairs_process", "pairs_skip",
            "videos_process", "videos_skip"
        ])

    pairs = pairs.reset_index(drop=True)
    fps_arr   = pairs["fps"].to_numpy(dtype=float)
    stride    = pairs["stride"].to_numpy(dtype=int)
    req_arr   = pairs["required_fps"].to_numpy(dtype=float)
    uniq_req  = sorted(np.unique(req_arr))

    skip_by_ms = {}
    rows = []

    for ms in window_ms_list:
        ms = float(ms)
        if ms <= 0:
            skip = np.zeros_like(stride, dtype=bool)  # clean rows never skipped by Rule #1
        else:
            # NOTE: window_ms is an absolute window SIZE (not radius)
            window_frames = np.rint(fps_arr * ms / 1000.0).astype(int)
            window_frames[window_frames < 1] = 1
            # skip = window_frames < stride
            skip = window_frames < 2  # skip if no chance of perturbation

        skip_by_ms[ms] = skip

        # Per required_fps breakdown
        for r in uniq_req:
            sel = (req_arr == r)
            total = int(sel.sum())
            if total == 0:
                continue
            s_mask = skip & sel
            p_mask = (~skip) & sel
            pairs_skip = int(s_mask.sum())
            pairs_proc = int(p_mask.sum())

            vids_proc = pairs.loc[p_mask, "video_path"].astype(str).nunique()
            vids_skip = pairs.loc[s_mask, "video_path"].astype(str).nunique()

            rows.append({
                "ms": ms,
                "required_fps": float(r),
                "pairs_total": total,
                "pairs_process": pairs_proc,
                "pairs_skip": pairs_skip,
                "videos_process": int(vids_proc),
                "videos_skip": int(vids_skip),
            })

    summary_df = pd.DataFrame(rows)
    return skip_by_ms, summary_df

def _print_rule1_summary(summary_df: pd.DataFrame, allow_small_perturb: bool):
    """
    Pretty-print Rule #1 precheck: how many (video×fps) pairs and unique videos
    would be processed/skipped per ms and per required_fps.
    """
    if summary_df.empty:
        print("Rule #1 precheck: no items.")
        return

    if allow_small_perturb:
        print("Rule #1 is DISABLED (--allow-small-perturb); numbers below are hypothetical.")
    else:
        print("Rule #1 is ENABLED (tiny windows will be skipped).")

    # Totals per ms (across all required_fps)
    g = (summary_df.groupby("ms", as_index=False)
         .agg({"pairs_total":"sum","pairs_process":"sum","pairs_skip":"sum",
               "videos_process":"sum","videos_skip":"sum"})
         .sort_values("ms"))
    print("\nRule #1 precheck — totals by window (ms) across required_fps:")
    for _, r in g.iterrows():
        ms = r["ms"]
        print(f"  ms={ms:g}: pairs proc/skip/total = {int(r['pairs_process'])}/"
              f"{int(r['pairs_skip'])}/{int(r['pairs_total'])} | "
              f"videos proc/skip = {int(r['videos_process'])}/{int(r['videos_skip'])}")

    # Per required_fps details
    print("\nRule #1 precheck — per window (ms) × required_fps:")
    for ms, sub in summary_df.sort_values(["ms", "required_fps"]).groupby("ms"):
        print(f"  ms={float(ms):g}")
        for _, r in sub.iterrows():
            rf = r["required_fps"]
            print(f"    req_fps={rf:g}: pairs {int(r['pairs_process'])} proc, "
                  f"{int(r['pairs_skip'])} skip (of {int(r['pairs_total'])}); "
                  f"videos {int(r['videos_process'])} proc, {int(r['videos_skip'])} skip")

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark_data/unified_benchmarks.csv")
    ap.add_argument("--outdir",  default="results")
    ap.add_argument("--outfile", default="our_criterion_results.csv")
    ap.add_argument("--required-fps", default="8,3", help="Comma list, e.g. '8,3'")
    ap.add_argument("--compute-clip", action="store_true")
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--gen-sources",  default="vf,gv,ng")
    ap.add_argument("--real-sources", default="vf,gv")
    ap.add_argument("--perturb-ms", default="0, 64, 128, 512, 1024",
                    help="Comma list of WINDOW sizes in milliseconds; each produces separate rows.")
    ap.add_argument("--switch-threshold", type=float, default=0.995,
                    help="Threshold for subdiag_1_switch = diag_max if diag_max>thr else diag_min.")

    # Rule #1: default = enabled (skip tiny perturb windows). Set to disable.
    ap.add_argument("--allow-small-perturb", action="store_true",
                    help="If set, DO NOT skip when window_ms frames < sampling stride (default is to skip).")

    # Rule #2: effective-fps ratio tolerance (default 5%)
    ap.add_argument("--fps-ratio-tol", type=float, default=0.05,
                    help="Relative tolerance for effective fps around required fps (default 0.05 = 5%). Rows outside are skipped. "
                         "Set very large (>=100) to effectively disable.")

    # Rule #3: optional cap reals by generated count per required_fps (default OFF)
    ap.add_argument("--cap-reals-to-gen-per-fps", action="store_true",
                    help="If set, stop processing real videos for a given required_fps once their UNIQUE count "
                         "reaches the number of generated videos within that required_fps tolerance window.")

    # Optional: reproducibility for perturb order
    ap.add_argument("--perturb-seed", type=int, default=42)

    # Debug: sample up to N pairs per required_fps group before running (so counts/prints reflect reality)
    ap.add_argument("--debug-per-rfps", type=int, default=None,
                    help="If set, sample up to N video×fps rows per required_fps before processing (useful for quick debug runs).")

    args = ap.parse_args()
    print("ARGS:", vars(args))

    # Load manifest
    df = pd.read_csv(args.benchmark)
    print(f"Loaded benchmark: {args.benchmark} ({len(df)} rows)")

    # Normalize key columns for robust matching
    if "benchmark" in df.columns:
        df["benchmark"] = df["benchmark"].astype(str).str.strip().str.lower()
    else:
        raise SystemExit("Manifest missing required column 'benchmark'")
    if "label" not in df.columns:
        raise SystemExit("Manifest missing required column 'label'")
    if "fps" not in df.columns:
        raise SystemExit("Manifest missing required column 'fps'")
    if "video_path" not in df.columns:
        raise SystemExit("Manifest missing required column 'video_path'")

    # Show manifest breakdown before any filtering
    br0 = (df.groupby(["label","benchmark"])
             .size().rename("n").reset_index()
             .sort_values(["label","benchmark"]))
    print("Manifest breakdown (raw):")
    print(br0.to_string(index=False))

    # Parse required lists
    req_fps_list = parse_list(args.required_fps, float)
    window_ms_list = parse_list(args.perturb_ms, float)

    # Source sets (case-insensitive; 'all' supported)
    all_bench = set(df["benchmark"].unique().tolist())
    want_gen  = parse_sources(args.gen_sources,  allowed_from_df=all_bench, default_csv="vf,gv,ng")
    want_real = parse_sources(args.real_sources, allowed_from_df=all_bench, default_csv="vf,gv")

    # Filter by sources (vectorized)
    m_gen  = (df["label"].astype(int) == 1) & (df["benchmark"].isin(want_gen))
    m_real = (df["label"].astype(int) == 0) & (df["benchmark"].isin(want_real))
    df = df[m_gen | m_real].copy()
    print(f"After source filter: {len(df)} rows")

    # Guard invalid/NaN fps up front, so they never enter the worklist
    fps_ok = np.isfinite(df["fps"].astype(float)) & (df["fps"].astype(float) > 0)
    filtered_invalid_fps = int((~fps_ok).sum())
    df = df[fps_ok].copy()
    if filtered_invalid_fps > 0:
        print(f"Filtered upfront due to invalid fps (<=0 or NaN): {filtered_invalid_fps}")

    # Expand to (video, required_fps) pairs and apply Rule #2 vectorially
    pairs = _expand_by_required_fps(df, req_fps_list)
    pairs = _apply_fps_ratio_tol(pairs, args.fps_ratio_tol)

    # Optional Rule #3 (cap reals to #gens within the same req_fps window)
    if args.cap_reals_to_gen_per_fps:
        pairs = _cap_reals_per_reqfps(pairs)

    # Debug sampler: enforce up to N per required_fps group (so progress/summary are accurate)
    if args.debug_per_rfps is not None and args.debug_per_rfps > 0:
        sampled = []
        for r, g in pairs.groupby("required_fps", sort=False):
            sampled.append(g.head(int(args.debug_per_rfps)))
        pairs = pd.concat(sampled, ignore_index=True)

    pairs = pairs.reset_index(drop=True)
    
    _print_breakdown("Worklist after tol/cap", pairs)
    total_pairs = len(pairs)
    if total_pairs == 0:
        print("Nothing to process after filtering; exiting.")
        return

    # --- Rule #1 precomputation (per-ms skip masks + summary) ---
    skip_by_ms, rule1_summary = _rule1_skip_masks_by_ms(pairs, window_ms_list)
    _print_rule1_summary(rule1_summary, args.allow_small_perturb)

    # ---------------------------
    # Processing loop
    # ---------------------------
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / args.outfile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    bad_fps_ct_runtime = 0
    too_few_ct = 0

    for i, row in pairs.iterrows():
        video_path = row["video_path"]
        clip_path  = row.get("clip_path", None)
        bench      = row["benchmark"]
        label      = int(row["label"])
        model      = row.get("model", np.nan)
        fps        = float(row["fps"])
        req_fps    = float(row["required_fps"])
        eff_pair   = float(row["effective_fps"])

        # --- CLEAN row if 0 is in --perturb-ms
        if any(ms == 0 for ms in window_ms_list):
            out = video_to_criterion(
                video_path=video_path,
                fps=fps,
                required_fps=req_fps,
                clip_path=clip_path,
                compute_clip=args.compute_clip,
                max_frames=args.max_frames,
                device=device,
                switch_threshold=args.switch_threshold
            )
            if out["note"] == "bad_fps":
                bad_fps_ct_runtime += 1
            elif out["note"] in ("too_few_frames", "no_clip_path"):
                too_few_ct += 1
            else:
                results.append({
                    "video_path": video_path,
                    "clip_path": clip_path,
                    "benchmark": bench,
                    "label": label,
                    "model": model,
                    "fps": fps,                          # original fps (strict)
                    "required_fps": req_fps,
                    "effective_fps": out.get("effective_fps", eff_pair),
                    "variant": "clean",
                    "perturb_radius_ms": 0.0,  # kept column name for backward-compat
                    "subdiag_1_max": out["subdiag_1_max"],
                    "subdiag_1_maxdiff": out["subdiag_1_maxdiff"],
                    "subdiag_1_min": out.get("subdiag_1_min", np.nan),
                    "subdiag_1_mindiff": out.get("subdiag_1_mindiff", np.nan),
                    "subdiag_1_switch": out.get("subdiag_1_switch", np.nan),
                    "switch_threshold": float(args.switch_threshold),
                    "num_frames_used": out["num_frames_used"],
                    "note": out["note"],
                })

        # --- PERTURBED rows for each ms > 0 (Rule #1 applied via precomputed masks)
        for ms in [m for m in window_ms_list if m > 0]:
            if not args.allow_small_perturb:
                if skip_by_ms[float(ms)][i]:
                    continue

            # NOTE: video_to_criterion_perturbed returns subdiag_1_switch natively
            p = video_to_criterion_perturbed(
                video_path=video_path,
                fps=fps,
                required_fps=req_fps,
                clip_path=clip_path,
                compute_clip=args.compute_clip,
                max_frames=args.max_frames,
                device=device,
                perturb_radius_ms=ms,  # treated as WINDOW SIZE (ms) in the perturbed path
                perturb_center=None,
                perturb_seed=args.perturb_seed,
                switch_threshold=args.switch_threshold
            )

            if p["note"] == "bad_fps":
                bad_fps_ct_runtime += 1
                continue
            if p["note"] in ("too_few_frames", "no_clip_path"):
                too_few_ct += 1
                continue

            results.append({
                "video_path": video_path,
                "clip_path": clip_path,
                "benchmark": bench,
                "label": label,
                "model": model,
                "fps": fps,
                "required_fps": req_fps,
                "effective_fps": p.get("effective_fps", eff_pair),
                "variant": f"pert_ms{ms:g}",
                "perturb_radius_ms": float(ms),  # column name retained
                "subdiag_1_max": p["subdiag_1_max"],
                "subdiag_1_maxdiff": p["subdiag_1_maxdiff"],
                "subdiag_1_min": p.get("subdiag_1_min", np.nan),
                "subdiag_1_mindiff": p.get("subdiag_1_mindiff", np.nan),
                "subdiag_1_switch": p.get("subdiag_1_switch", np.nan),
                "switch_threshold": float(args.switch_threshold),
                "num_frames_used": p["num_frames_used"],
                "note": p["note"],
            })

        # progress
        if (i + 1) % 100 == 0:
            print(f"{i+1} / {total_pairs} video×fps rows processed...")

    # ---------------------------
    # Write output
    # ---------------------------
    if not results:
        print("No valid results; nothing to write.")
        return

    out_df = pd.DataFrame(results)
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / args.outfile
    out_df.to_csv(out_csv, index=False)
    print(f"\nWrote: {out_csv}")
    print(f"Invalid FPS filtered upfront : {filtered_invalid_fps}")
    print(f"Bad FPS rows at runtime      : {bad_fps_ct_runtime}")
    print(f"Missing/short clip skipped   : {too_few_ct}")
    print(f"Rows written                 : {len(out_df)}")

if __name__ == "__main__":
    main()
