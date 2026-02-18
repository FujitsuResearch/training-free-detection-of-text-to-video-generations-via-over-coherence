#!/usr/bin/env python3
import os, json, math, warnings
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import imageio

# optional reuse of your CLIP embedding pipeline
try:
    from embed_videos import compute_video_clip_embeddings as _compute_clip_impl  # if present
except Exception:
    _compute_clip_impl = None

from transformers import CLIPModel, AutoImageProcessor

def _effective_fps(orig_fps: float, required_fps: float) -> float:
    ds = max(1, int(round(float(orig_fps) / float(required_fps))))
    return float(orig_fps) / ds

def _downsample_stride(orig_fps: float, required_fps: float) -> int:
    return max(1, int(round(float(orig_fps) / float(required_fps))))

def _load_clip_pt(pt_path: str):
    """Robust loader for per-frame CLIP embeddings saved to a .pt file (FULL FPS)."""
    obj = torch.load(pt_path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        emb = obj
    elif isinstance(obj, dict):
        for k in ["clip", "clip_embs", "clip_embeddings", "embeddings", "features", "emb"]:
            if k in obj and isinstance(obj[k], (torch.Tensor, list)):
                emb = obj[k]
                break
        else:
            candidates = [v for v in obj.values() if isinstance(v, torch.Tensor)]
            if candidates:
                emb = candidates[0]
            else:
                raise ValueError(f"Unrecognized .pt structure keys={list(obj.keys())}")
    elif isinstance(obj, list):
        emb = torch.stack(obj)
    else:
        raise ValueError("Unsupported .pt object type")
    if isinstance(emb, list):
        emb = torch.stack(emb)
    emb = emb.float()
    return emb  # (T_full, D)

def _compute_clip_simple_full(video_path: str, max_frames: Optional[int] = None, device=None) -> torch.Tensor:
    """Compute CLIP embeddings at FULL FPS (no temporal stride)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    proc  = AutoImageProcessor.from_pretrained("openai/clip-vit-large-patch14")

    rdr = imageio.get_reader(video_path, format="ffmpeg")
    feats = []
    for i, frame in enumerate(rdr):
        im = torch.tensor(frame)  # HWC, uint8
        inputs = proc(images=im.numpy(), return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs).detach().cpu().float()  # (1, D)
        feats.append(f[0])
        if max_frames is not None and len(feats) >= max_frames:
            break
    rdr.close()

    if not feats:
        return torch.empty((0, 768))
    emb = torch.stack(feats, dim=0)  # (T_full, D)
    return emb

def _cosine_subdiag1(emb: torch.Tensor) -> np.ndarray:
    """Return C[i,i+1] over time WITHOUT forming full matrix."""
    if emb.numel() == 0 or emb.shape[0] < 2:
        return np.array([], dtype=np.float32)
    x = emb / (emb.norm(dim=1, keepdim=True) + 1e-8)
    d = (x[:-1] * x[1:]).sum(dim=1)            # (T-1,)
    return d.cpu().numpy().astype(np.float32)

def our_criterion_legacy(subdiag1: np.ndarray) -> float:
    if subdiag1.size == 0:
        return float("nan")
    return float(np.max(subdiag1))

def our_criterion(subdiag1: np.ndarray) -> float:
    if subdiag1.size < 2:
        return float("nan")
    diffs = np.abs(np.diff(subdiag1))
    return float(np.max(diffs))

def our_criterion_legacy_min(subdiag1: np.ndarray) -> float:
    if subdiag1.size == 0:
        return float("nan")
    return float(np.min(subdiag1))

def our_criterion_min(subdiag1: np.ndarray) -> float:
    if subdiag1.size < 2:
        return float("nan")
    diffs = np.abs(np.diff(subdiag1))
    return float(np.min(diffs))

def criterion_switch_max_else_min(subdiag1: np.ndarray, thr: float = 0.995) -> float:
    """Return diag_max if diag_max > thr, else diag_min."""
    if subdiag1.size == 0:
        return float("nan")
    mx = float(np.max(subdiag1))
    mn = float(np.min(subdiag1))
    return mx if mx > float(thr) else mn

# -------------------------------
# NEW: perturbation & utilities
# -------------------------------
def perturb_embeddings_window_ms(
    emb_full: torch.Tensor,
    orig_fps: float,
    radius_ms: float,
    *,
    center: Optional[int] = None,
    seed: Optional[int] = None
) -> torch.Tensor:
    """
    Shuffle (permute) the order of frames within a small window on FULL-FPS embeddings.
    The perturbation is performed BEFORE any down-sampling.

    Parameters
    ----------
    emb_full : (T_full, D) torch.FloatTensor
    orig_fps : original video fps (float)
    radius_ms : radius in milliseconds (float, small)
    center : optional center index on full-FPS timeline; if None -> random
    seed   : rng seed used when center is None

    Returns
    -------
    torch.Tensor with same shape and dtype.
    """
    T = int(emb_full.shape[0])
    if T < 2:
        return emb_full

    if not (isinstance(orig_fps, (int, float)) and np.isfinite(orig_fps) and orig_fps > 0):
        warnings.warn("perturb_embeddings_window_ms: invalid orig_fps; skipping perturbation.")
        return emb_full

    radius_frames = int(round(float(radius_ms) * float(orig_fps) / 1000.0))
    radius_frames = max(1, radius_frames)

    if radius_frames > T // 4:
        warnings.warn(f"Perturb radius {radius_ms} ms (~{radius_frames} frames) is large vs video length {T}; "
                      "continuing but this may be perceptible.")

    # pick center if needed
    if center is None:
        rng = np.random.default_rng(seed if seed is not None else 0)
        # keep the window inside [0, T-1]
        lo = radius_frames
        hi = max(radius_frames, T - radius_frames - 1)
        center = int(rng.integers(low=lo, high=hi+1))

    a = max(0, center - radius_frames)
    b = min(T - 1, center + radius_frames)
    if b <= a:
        return emb_full

    idx = np.arange(a, b + 1)
    rng = np.random.default_rng(seed if seed is not None else 0)
    rng.shuffle(idx)

    out = emb_full.clone()
    out[a:b+1] = emb_full[idx]
    return out

def _downsample_after_perturb(emb_full: torch.Tensor, orig_fps: float, required_fps: float, max_frames: Optional[int]) -> Tuple[torch.Tensor, float, int]:
    stride = _downsample_stride(orig_fps, required_fps)
    eff = _effective_fps(orig_fps, required_fps)
    emb = emb_full[::stride]
    if max_frames is not None and emb.shape[0] > max_frames:
        emb = emb[:max_frames]
    return emb, eff, stride

def _compute_or_load_full(video_path: str, clip_path: Optional[str], compute_clip: bool, max_frames: Optional[int], device=None) -> Tuple[Optional[torch.Tensor], str]:
    """Return FULL-FPS embeddings (no stride applied) and a note string."""
    note = "loaded"
    if compute_clip:
        if _compute_clip_impl is not None:
            emb = _compute_clip_impl(video_path, stride=1, max_frames=max_frames, device=device)
            if isinstance(emb, np.ndarray):
                emb = torch.from_numpy(emb).float()
            note = "computed"
        else:
            emb = _compute_clip_simple_full(video_path, max_frames=max_frames, device=device)
            note = "computed"
    else:
        if clip_path and Path(clip_path).exists():
            emb = _load_clip_pt(clip_path)
            if emb.ndim != 2:
                emb = emb.view(emb.shape[0], -1)
            if max_frames is not None and emb.shape[0] > max_frames:
                emb = emb[:max_frames]
            note = "loaded"
        else:
            return None, "no_clip_path"
    return emb, note

def compute_subdiag_series(
    video_path: str,
    fps: float,
    required_fps: float,
    *,
    clip_path: Optional[str] = None,
    compute_clip: bool = False,
    max_frames: int = 64,
    device=None,
    perturb_radius_ms: Optional[float] = None,
    perturb_center: Optional[int] = None,
    perturb_seed: Optional[int] = None
) -> dict:
    """
    Return the sub-diagonal time-series after (optional) perturbation + downsampling.
    """
    if not (isinstance(fps, (int, float)) and np.isfinite(fps) and fps > 0):
        return {"series": np.array([], dtype=np.float32), "effective_fps": float("nan"), "stride": 1, "note": "bad_fps"}

    emb_full, note = _compute_or_load_full(video_path, clip_path, compute_clip, max_frames, device)
    if emb_full is None or emb_full.shape[0] < 2:
        return {"series": np.array([], dtype=np.float32), "effective_fps": _effective_fps(fps, required_fps), "stride": _downsample_stride(fps, required_fps), "note": note}

    if perturb_radius_ms and perturb_radius_ms > 0:
        emb_full = perturb_embeddings_window_ms(emb_full, fps, perturb_radius_ms, center=perturb_center, seed=perturb_seed)

    emb_ds, eff, stride = _downsample_after_perturb(emb_full, fps, required_fps, max_frames)
    if emb_ds.shape[0] < 2:
        return {"series": np.array([], dtype=np.float32), "effective_fps": eff, "stride": stride, "note": "too_few_frames"}
    series = _cosine_subdiag1(emb_ds)
    return {"series": series, "effective_fps": eff, "stride": stride, "note": note, "num_frames_used": int(emb_ds.shape[0])}

def perturb_embeddings_tile_ms(
    emb_full: torch.Tensor,
    orig_fps: float,
    window_ms: float,
    *,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    NEW: Divide FULL-FPS timeline into non-overlapping windows of size `window_ms`,
    and randomly permute frames INSIDE EACH window independently.

    This is a stronger, spatially-uniform perturbation than a single local shuffle.
    """
    T = int(emb_full.shape[0])
    if T < 2:
        return emb_full

    if not (isinstance(orig_fps, (int, float)) and np.isfinite(orig_fps) and orig_fps > 0):
        return emb_full

    # convert absolute window size (ms) -> frames (>=1)
    window_frames = int(round(float(window_ms) * float(orig_fps) / 1000.0))
    window_frames = max(1, window_frames)

    out = emb_full.clone()
    rng = np.random.default_rng(seed if seed is not None else 0)

    # walk in non-overlapping chunks
    for start in range(0, T, window_frames):
        stop = min(T, start + window_frames)
        if stop - start <= 1:
            continue
        idx = np.arange(start, stop)
        perm = rng.permutation(idx.shape[0])
        out[start:stop] = emb_full[idx[perm]]
    return out

# -------------------------------
# Clean path (unchanged behavior)
# -------------------------------

def video_to_criterion(
    video_path: str,
    fps: float,
    required_fps: float,
    clip_path: str = None,
    compute_clip: bool = False,
    max_frames: int = 64,
    device=None,
    switch_threshold: float = 0.995,   # NEW
):
    
    """
    Clean criteria (no perturbation).  KEPT UNCHANGED.
    """
    if not (isinstance(fps, (int, float)) and np.isfinite(fps) and fps > 0):
        return {
            "video_path": video_path,
            "required_fps": required_fps,
            "effective_fps": float("nan"),
            "subdiag_1_max": float("nan"),
            "subdiag_1_maxdiff": float("nan"),
            "subdiag_1_min": float("nan"),
            "subdiag_1_mindiff": float("nan"),
            "num_frames_used": 0,
            "note": "bad_fps"
        }

    stride = _downsample_stride(fps, required_fps)
    eff = _effective_fps(fps, required_fps)

    emb = None
    note = "loaded"
    if compute_clip:
        if _compute_clip_impl is not None:
            emb = _compute_clip_impl(video_path, stride=stride, max_frames=max_frames, device=device)
            if isinstance(emb, np.ndarray):
                emb = torch.from_numpy(emb).float()
        else:
            # simple path computes with stride directly
            model = None  # to satisfy linter
            emb = None
            emb = _compute_clip_simple_full(video_path, max_frames=None, device=device)[::stride]
            if max_frames is not None and emb.shape[0] > max_frames:
                emb = emb[:max_frames]
        note = "computed"
    else:
        if clip_path and Path(clip_path).exists():
            emb = _load_clip_pt(clip_path)
            if emb.ndim != 2:
                emb = emb.view(emb.shape[0], -1)
            emb = emb[::stride]
            if max_frames is not None and emb.shape[0] > max_frames:
                emb = emb[:max_frames]
        else:
            return {
                "video_path": video_path,
                "required_fps": required_fps,
                "effective_fps": eff,
                "subdiag_1_max": float("nan"),
                "subdiag_1_maxdiff": float("nan"),
                "subdiag_1_min": float("nan"),
                "subdiag_1_mindiff": float("nan"),
                "num_frames_used": 0,
                "note": "no_clip_path"
            }

    if emb is None or emb.shape[0] < 2:
        return {
            "video_path": video_path,
            "required_fps": required_fps,
            "effective_fps": eff,
            "subdiag_1_max": float("nan"),
            "subdiag_1_maxdiff": float("nan"),
            "subdiag_1_min": float("nan"),
            "subdiag_1_mindiff": float("nan"),
            "num_frames_used": 0,
            "note": "too_few_frames"
        }

    d = _cosine_subdiag1(emb)
    legacy = our_criterion_legacy(d)          # subdiag_1_max
    ours   = our_criterion(d)                 # subdiag_1_maxdiff (unchanged)
    legacy_min = our_criterion_legacy_min(d)  # subdiag_1_min
    ours_min   = our_criterion_min(d)         # subdiag_1_mindiff

    switch_val = criterion_switch_max_else_min(d, thr=switch_threshold)



    return {
        "video_path": video_path,
        "required_fps": required_fps,
        "effective_fps": eff,
        "subdiag_1_max": legacy,
        "subdiag_1_maxdiff": ours,
        "subdiag_1_min": legacy_min,
        "subdiag_1_mindiff": ours_min,
        "subdiag_1_switch": switch_val,          
        "switch_threshold": float(switch_threshold),  
        "num_frames_used": int(emb.shape[0]),
        "note": note
    }

# -------------------------------
# NEW: perturbed criteria (separate)
# -------------------------------
def video_to_criterion_perturbed(
    video_path: str,
    fps: float,
    required_fps: float,
    *,
    clip_path: Optional[str] = None,
    compute_clip: bool = False,
    max_frames: int = 64,
    device=None,
    perturb_radius_ms: float,
    perturb_center: Optional[int] = None,
    perturb_seed: Optional[int] = None,
    switch_threshold: float = 0.995,   # NEW
) -> dict:
    """
    Compute criteria AFTER applying a tiny local permutation window
    on FULL-FPS embeddings (before downsampling).
    Returns subdiag_1_max / subdiag_1_min / ... and subdiag_1_switch
    where switch = diag_max if diag_max>thr else diag_min.
    """
    if not (isinstance(fps, (int, float)) and np.isfinite(fps) and fps > 0):
        return {"video_path": video_path, "required_fps": required_fps, "effective_fps": float("nan"),
                "subdiag_1_max": float("nan"), "subdiag_1_maxdiff": float("nan"),
                "subdiag_1_min": float("nan"), "subdiag_1_mindiff": float("nan"),
                "subdiag_1_switch": float("nan"), "switch_threshold": float(switch_threshold),
                "num_frames_used": 0, "note": "bad_fps", "perturb_radius_ms": perturb_radius_ms}

    emb_full, note = _compute_or_load_full(video_path, clip_path, compute_clip, max_frames, device)
    if emb_full is None or emb_full.shape[0] < 2:
        return {"video_path": video_path, "required_fps": required_fps,
                "effective_fps": _effective_fps(fps, required_fps),
                "subdiag_1_max": float("nan"), "subdiag_1_maxdiff": float("nan"),
                "subdiag_1_min": float("nan"), "subdiag_1_mindiff": float("nan"),
                "subdiag_1_switch": float("nan"), "switch_threshold": float(switch_threshold),
                "num_frames_used": 0, "note": note, "perturb_radius_ms": perturb_radius_ms}



    # OLD (single random window):
    # emb_full = perturb_embeddings_window_ms(emb_full, fps, perturb_radius_ms,
    #                                         center=perturb_center, seed=perturb_seed)

    # NEW (tile the whole timeline and shuffle inside each non-overlapping window):
    emb_before = emb_full.clone()
    emb_full = perturb_embeddings_tile_ms(
        emb_full, fps, perturb_radius_ms,  # treated as WINDOW SIZE (ms)
        seed=perturb_seed
    )
    # # print a diff metric if you want
    # diff_metric = float(torch.norm(emb_full - emb_before).item())
    # print(f"Perturb diff metric: {diff_metric:.6f}")


    emb_ds, eff, _stride = _downsample_after_perturb(emb_full, fps, required_fps, max_frames)
    if emb_ds.shape[0] < 2:
        return {"video_path": video_path, "required_fps": required_fps, "effective_fps": eff,
                "subdiag_1_max": float("nan"), "subdiag_1_maxdiff": float("nan"),
                "subdiag_1_min": float("nan"), "subdiag_1_mindiff": float("nan"),
                "subdiag_1_switch": float("nan"), "switch_threshold": float(switch_threshold),
                "num_frames_used": int(emb_ds.shape[0]), "note": "too_few_frames",
                "perturb_radius_ms": perturb_radius_ms}

    d = _cosine_subdiag1(emb_ds)
    legacy     = our_criterion_legacy(d)
    ours       = our_criterion(d)
    legacy_min = our_criterion_legacy_min(d)
    ours_min   = our_criterion_min(d)
    switch_val = criterion_switch_max_else_min(d, thr=switch_threshold)

    return {"video_path": video_path, "required_fps": required_fps, "effective_fps": eff,
            "subdiag_1_max": legacy, "subdiag_1_maxdiff": ours,
            "subdiag_1_min": legacy_min, "subdiag_1_mindiff": ours_min,
            "subdiag_1_switch": switch_val, "switch_threshold": float(switch_threshold),
            "num_frames_used": int(emb_ds.shape[0]), "note": f"perturbed({perturb_radius_ms}ms)",
            "perturb_radius_ms": float(perturb_radius_ms)}
