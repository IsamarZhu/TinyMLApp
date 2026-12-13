#!/usr/bin/env python3
"""Evaluate frame-skipping schedules from the TinyMLApp strategy table on DAVIS (and optional VOTSt/VOST).

Uses LightHQ-SMem's PyTorch pipeline (`hqsmem.api.build_pipeline`) and exact evaluator metrics
(`LightHQ-SMem/evaluator/vos_metrics.py`: J, F, J&F, and VOTS-style Q/Acc/Rob/NRE/DRE/ADQ).
Supports Apple Silicon MPS acceleration (moving only two unsupported DINO interpolation ops to CPU
with verified parity) or CPU, across worker processes, and computes iPhone 17 Pro Max FP16+All
latency projections matching both the 640x360 app model and the measured DAVIS 480p medians.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
from pathlib import Path
import statistics
import sys
import time
import types
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
LIGHTHQ_DIR = REPO_ROOT / "LightHQ-SMem"
EVAL_DIR = LIGHTHQ_DIR / "evaluator"
DEFAULT_CONFIG = LIGHTHQ_DIR / "configs" / "deaott__efficientvit_sam_l0.json"
DEFAULT_WEIGHTS = REPO_ROOT / "TinyMLApp" / ".benchmark-data" / "weights"
DEFAULT_DAVIS = REPO_ROOT / "final_project" / "hq-smem-deaot-sam-integrations" / "dmaot" / "datasets" / "DAVIS"
DEFAULT_OUT = REPO_ROOT / "TinyMLApp" / "benchmark results" / "davis_vost_frame_skipping.json"

# Measured iPhone 17 Pro Max (iPhone18,2) FP16+All stage medians (ms):
# 1) App 3-object 640x360 constants from benchmark_frame_skipping.py (fp16_all_compute.json)
IPHONE17_APP_640 = {
    "tracker_base_ms": 29.48,
    "dino_ms": 16.04,
    "sam_ms": 44.22,
    "refine_swift_ms": 18.38,
    "smem_swift_ms": 1.69,
}
# 2) Measured DAVIS 1-object 854x480 stage medians (davis_fp16_all_prewarm_every3frames.json)
IPHONE17_DAVIS_480P = {
    "tracker_base_ms": 29.26 + 5.99 + 2.58 + 1.67 + 3.42 + 0.97 + 0.01,  # 43.90 ms
    "dino_ms": 15.83,
    "sam_ms": 36.32 + 6.97,  # 43.29 ms (encoder + decoder)
    "refine_swift_ms": 3.33 + 0.03 + 1.27,  # mask processing + dino read + packer delta
    "smem_swift_ms": 1.12,
}

STRATEGIES = [
    {"name": "every_1 (baseline)", "mode": "interval", "interval": 1, "skipped_policy": "tracker_only", "conf": None},
    {"name": "every_2", "mode": "interval", "interval": 2, "skipped_policy": "tracker_only", "conf": None},
    {"name": "every_3 (current app)", "mode": "interval", "interval": 3, "skipped_policy": "tracker_only", "conf": None},
    {"name": "every_5", "mode": "interval", "interval": 5, "skipped_policy": "tracker_only", "conf": None},
    {"name": "every_10", "mode": "interval", "interval": 10, "skipped_policy": "tracker_only", "conf": None},
    {"name": "smem_only (frame 30)", "mode": "smem_only", "interval": 30, "skipped_policy": "tracker_only", "conf": None},
    {"name": "tracker_only (no SAM/DINO)", "mode": "tracker_only", "interval": 999, "skipped_policy": "tracker_only", "conf": None},
    {"name": "every_3 + iou_sam", "mode": "interval", "interval": 3, "skipped_policy": "iou_sam", "conf": None},
    {"name": "every_5 + iou_sam", "mode": "interval", "interval": 5, "skipped_policy": "iou_sam", "conf": None},
    {"name": "conf<0.90 max=10", "mode": "confidence", "interval": 10, "skipped_policy": "tracker_only", "conf": 0.90},
    {"name": "conf<0.93 max=10", "mode": "confidence", "interval": 10, "skipped_policy": "tracker_only", "conf": 0.93},
    {"name": "conf<0.95 max=10", "mode": "confidence", "interval": 10, "skipped_policy": "tracker_only", "conf": 0.95},
    {"name": "conf<0.93 max=15", "mode": "confidence", "interval": 15, "skipped_policy": "tracker_only", "conf": 0.93},
]


def _ensure_imports():
    for p in (str(LIGHTHQ_DIR), str(EVAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _patch_mps_appearance(pipe):
    """Run two MPS-unsupported DINO F.interpolate calls on CPU while keeping ViT + tracker + SAM on MPS."""
    if pipe.appearance is None or pipe.device.type != "mps":
        return

    def mps_preprocess(self, image):
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        gh, gw = self.grid_for(h, w)
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(
            x,
            size=(gh * self.patch_size, gw * self.patch_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).to(self.device)
        return (x - self.mean) / self.std

    def mps_pool_many(self, masks):
        if self.feature_map is None:
            raise RuntimeError("encode() must be called before pooling descriptors")
        if len(masks) == 0:
            return []
        stacked = np.stack([np.asarray(m, dtype=bool) for m in masks])
        if stacked.shape[1:] != tuple(self.image_size):
            raise ValueError("mask size does not match the encoded image")
        w = torch.from_numpy(stacked).to(dtype=torch.float32)[:, None]
        w = F.interpolate(w, size=self.grid_size, mode="area")[:, 0].to(self.device)
        mass = w.flatten(1).sum(dim=1)
        pooled = torch.einsum("khw,chw->kc", w, self.feature_map)
        pooled = pooled / mass.clamp_min(1e-12)[:, None]
        norms = torch.linalg.vector_norm(pooled, dim=1)
        valid = (mass > 0) & torch.isfinite(norms) & (norms > 0)
        pooled = (pooled / norms.clamp_min(1e-12)[:, None]).cpu().numpy()
        valid = valid.cpu().numpy()
        return [pooled[k] if valid[k] else None for k in range(len(masks))]

    pipe.appearance.preprocess = types.MethodType(mps_preprocess, pipe.appearance)
    pipe.appearance.pool_many = types.MethodType(mps_pool_many, pipe.appearance)


def _build_config(base_cfg, strategy):
    cfg = copy.deepcopy(base_cfg)
    mode = strategy["mode"]
    if mode == "tracker_only":
        cfg["enable_dino"] = False
        cfg["enable_smem"] = False
        return cfg
    cfg["enable_dino"] = True
    cfg["enable_smem"] = True
    cfg["scheduler"]["skipped_frame_policy"] = strategy["skipped_policy"]
    if mode == "interval":
        cfg["scheduler"]["dino_trigger"] = "interval"
        cfg["dino"]["every_n_frames"] = strategy["interval"]
    elif mode == "confidence":
        cfg["scheduler"]["dino_trigger"] = "confidence"
        cfg["scheduler"]["confidence_threshold"] = strategy["conf"]
        cfg["dino"]["every_n_frames"] = strategy["interval"]
    elif mode == "smem_only":
        # Trigger refinement only on memory-write frames (and visibility changes if any), never interval/conf.
        cfg["scheduler"]["dino_trigger"] = "confidence"
        cfg["scheduler"]["confidence_threshold"] = 1e-6
        cfg["dino"]["every_n_frames"] = 100000
        cfg["memory"]["long_term_interval"] = strategy["interval"]
    else:
        raise ValueError(f"Unknown strategy mode: {mode}")
    return cfg


def _load_davis_sequences(davis_root: Path, split: str = "val", limit: int = 0):
    names = (davis_root / "ImageSets" / "2017" / f"{split}.txt").read_text().split()
    if limit > 0:
        names = names[:limit]
    seqs = []
    for name in names:
        img_dir = davis_root / "JPEGImages" / "480p" / name
        ann_dir = davis_root / "Annotations" / "480p" / name
        frames = sorted(p.stem for p in img_dir.glob("*.jpg"))
        lab0 = np.array(Image.open(ann_dir / f"{frames[0]}.png"), dtype=np.uint8)
        objs = sorted(int(o) for o in np.unique(lab0) if o > 0)
        seqs.append({
            "dataset": "davis",
            "split": split,
            "name": name,
            "frames": frames,
            "annotated": set(frames),
            "objects": objs,
            "img_paths": [str(img_dir / f"{f}.jpg") for f in frames],
            "ann_paths": {f: str(ann_dir / f"{f}.png") for f in frames},
            "ign_paths": {},
        })
    return seqs


def _load_unified_sequences(ds_root: Path, dataset_name: str, split: str = "public", limit: int = 0):
    meta_path = ds_root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")
    meta = json.loads(meta_path.read_text())
    entries = meta.get("sequences", meta)
    names = sorted(entries.keys())
    if limit > 0:
        names = names[:limit]
    seqs = []
    for name in names:
        m = entries[name]
        frames = [os.path.splitext(f)[0] for f in m["frames"]]
        annotated = {os.path.splitext(f)[0] for f in m["annotated_frames"]}
        if m.get("evaluation_frames"):
            annotated &= {os.path.splitext(f)[0] for f in m["evaluation_frames"]}
        seqs.append({
            "dataset": dataset_name,
            "split": split,
            "name": name,
            "frames": frames,
            "annotated": annotated,
            "objects": [int(o) for o in m["objects"]],
            "img_paths": [str(ds_root / "JPEGImages" / name / f"{f}.jpg") for f in frames],
            "ann_paths": {f: str(ds_root / "Annotations" / name / f"{f}.png") for f in frames},
            "ign_paths": {f: str(ds_root / "Ignore" / name / f"{f}.png") for f in frames},
        })
    return seqs


def _object_lut(objects):
    fwd = np.zeros(256, dtype=np.uint8)
    inv = np.zeros(256, dtype=np.uint8)
    for i, oid in enumerate(sorted(objects), start=1):
        fwd[oid] = i
        inv[i] = oid
    return fwd, inv


def _worker_run_chunk(task):
    _ensure_imports()
    import vos_metrics as M
    from hqsmem.api import build_pipeline

    cfg, weights_dir, device, seqs, threads_per_worker = task
    if device == "cpu":
        torch.set_num_threads(threads_per_worker)

    torch.manual_seed(0)
    np.random.seed(0)
    pipe = build_pipeline(copy.deepcopy(cfg), weights_dir, device)
    _patch_mps_appearance(pipe)

    records = []
    for seq in seqs:
        fwd, inv = _object_lut(seq["objects"])
        # Instrument appearance.encode and refiner.set_image per sequence for exact DINO/SAM call counts.
        calls = {"dino": 0, "sam": 0, "mem_writes": 0}
        if pipe.appearance is not None:
            orig_encode = pipe.appearance.encode
            def count_encode(image, _orig=orig_encode, _c=calls):
                _c["dino"] += 1
                return _orig(image)
            pipe.appearance.encode = count_encode
        if pipe.refiner is not None:
            orig_set_image = pipe.refiner.set_image
            def count_set_image(image, _orig=orig_set_image, _c=calls):
                _c["sam"] += 1
                return _orig(image)
            pipe.refiner.set_image = count_set_image

        frames = seq["frames"]
        img0 = cv2.imread(seq["img_paths"][0], cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        lab0 = np.array(Image.open(seq["ann_paths"][frames[0]]), dtype=np.uint8)
        keep = np.isin(lab0, seq["objects"])
        lab0 = np.where(keep, lab0, 0).astype(np.uint8)

        t_seq = time.perf_counter()
        pipe.start(img0, fwd[lab0])
        start_dino = calls["dino"]
        calls["dino"] = 0
        calls["sam"] = 0

        per_obj = {o: [] for o in seq["objects"]}
        step_frames = len(frames) - 1
        for idx in range(1, len(frames)):
            fname = frames[idx]
            img = cv2.imread(seq["img_paths"][idx], cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            pred = pipe.step(img)
            if fname in seq["annotated"]:
                gt = np.array(Image.open(seq["ann_paths"][fname]), dtype=np.uint8)
                ign = None
                ign_p = seq["ign_paths"].get(fname)
                if ign_p and os.path.exists(ign_p):
                    a = np.array(Image.open(ign_p))
                    ign = (a > 127) if a.any() else None
                fs = M.frame_scores(inv[pred], gt, seq["objects"], ign)
                for o, val in fs.items():
                    per_obj[o].append(val)

        if device == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t_seq

        if pipe.appearance is not None:
            pipe.appearance.encode = orig_encode
        if pipe.refiner is not None:
            pipe.refiner.set_image = orig_set_image

        diag = pipe.diagnostics()
        mem_writes = int(diag.get("memory", {}).get("writes", 0))
        objs_summary = {str(o): M.summarize_object(v) for o, v in per_obj.items() if v}
        records.append({
            "dataset": seq["dataset"],
            "sequence": seq["name"],
            "step_frames": step_frames,
            "dino_calls": int(calls["dino"]),
            "sam_calls": int(calls["sam"]),
            "seed_dino": int(start_dino),
            "memory_writes": mem_writes,
            "trigger_reasons": diag.get("dino_trigger", {}).get("reasons", {}),
            "accepted_proposals": int(diag.get("refiner", {}).get("accepted_proposals", 0)),
            "total_proposals": int(diag.get("refiner", {}).get("total_proposals", 0)),
            "elapsed_s": round(elapsed, 3),
            "objects": objs_summary,
        })
    return records


def _project_latency(records, model_const):
    total_steps = sum(r["step_frames"] for r in records)
    total_dino = sum(r["dino_calls"] for r in records)
    total_sam = sum(r["sam_calls"] for r in records)
    total_mem = sum(r["memory_writes"] for r in records)
    if total_steps == 0:
        return {"mean_ms": 0.0, "effective_fps": 0.0}
    mean_ms = (
        model_const["tracker_base_ms"]
        + (total_dino / total_steps) * model_const["dino_ms"]
        + (total_sam / total_steps) * (model_const["sam_ms"] + model_const["refine_swift_ms"])
        + (total_mem / total_steps) * model_const["smem_swift_ms"]
    )
    return {
        "mean_ms": round(mean_ms, 2),
        "effective_fps": round(1000.0 / mean_ms, 2),
    }


def _aggregate_dataset(records):
    objs = []
    for r in records:
        objs.extend(v for v in r["objects"].values() if v)
    out = {"sequences": len(records), "objects": len(objs)}
    for k in ("J", "F", "JF", "Q", "Acc", "Rob", "NRE", "DRE", "ADQ"):
        vals = [o[k] for o in objs if k in o]
        if vals:
            out[k] = round(100.0 * float(np.mean(vals)) if k in ("J", "F", "JF") else float(np.mean(vals)), 4)
    total_steps = sum(r["step_frames"] for r in records)
    total_dino = sum(r["dino_calls"] for r in records)
    total_sam = sum(r["sam_calls"] for r in records)
    total_mem = sum(r["memory_writes"] for r in records)
    out["step_frames"] = total_steps
    out["dino_calls"] = total_dino
    out["sam_calls"] = total_sam
    out["dino_rate"] = round(total_dino / total_steps, 4) if total_steps else 0.0
    out["sam_rate"] = round(total_sam / total_steps, 4) if total_steps else 0.0
    out["memory_writes"] = total_mem
    reasons = {}
    for r in records:
        for k, v in r["trigger_reasons"].items():
            reasons[k] = reasons.get(k, 0) + int(v)
    out["trigger_reasons"] = reasons
    out["projected_ip17_app640"] = _project_latency(records, IPHONE17_APP_640)
    out["projected_ip17_davis480p"] = _project_latency(records, IPHONE17_DAVIS_480P)
    return out


def evaluate_dataset(dataset_name, seqs, base_cfg, weights_dir, device, workers, threads_per_worker, strategies, save_cb=None):
    print(f"\n=== Evaluating {dataset_name}: {len(seqs)} sequences, {sum(len(s['frames'])-1 for s in seqs)} step frames on {device} (workers={workers}) ===", flush=True)
    summary_rows = []
    for si, strat in enumerate(strategies, start=1):
        t0 = time.perf_counter()
        cfg = _build_config(base_cfg, strat)
        if workers <= 1:
            records = _worker_run_chunk((cfg, str(weights_dir), device, seqs, threads_per_worker))
        else:
            chunks = [seqs[i::workers] for i in range(workers) if seqs[i::workers]]
            tasks = [(cfg, str(weights_dir), device, chunk, threads_per_worker) for chunk in chunks]
            records = []
            with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
                for chunk_res in ex.map(_worker_run_chunk, tasks):
                    records.extend(chunk_res)
        agg = _aggregate_dataset(records)
        agg["strategy"] = strat["name"]
        agg["wall_s"] = round(time.perf_counter() - t0, 2)
        agg["per_sequence"] = records
        summary_rows.append(agg)
        if save_cb is not None:
            save_cb(summary_rows)
        metric_str = (
            f"J={agg.get('J', 0):.2f} F={agg.get('F', 0):.2f} J&F={agg.get('JF', 0):.2f} Q={agg.get('Q', 0):.4f}"
        )
        print(
            f"[{si}/{len(strategies)}] {strat['name']:28s} | {metric_str} | "
            f"DINO={agg['dino_calls']}/{agg['step_frames']} ({100*agg['dino_rate']:.1f}%) "
            f"SAM={agg['sam_calls']}/{agg['step_frames']} ({100*agg['sam_rate']:.1f}%) | "
            f"iP17_app={agg['projected_ip17_app640']['mean_ms']:.1f}ms ({agg['projected_ip17_app640']['effective_fps']:.1f}fps) | "
            f"wall={agg['wall_s']}s",
            flush=True,
        )
    return summary_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--davis-root", type=Path, default=DEFAULT_DAVIS)
    ap.add_argument("--davis-split", default="val")
    ap.add_argument("--votst-root", type=Path, default=None, help="Optional unified VOS votst root (JPEGImages/Annotations/Ignore/meta.json)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--limit-seqs", type=int, default=0)
    ap.add_argument("--strategies", nargs="*", default=None, help="Optional substring filter on strategy names")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    base_cfg = json.loads(args.config.read_text())
    selected = STRATEGIES
    if args.strategies:
        selected = [s for s in STRATEGIES if any(f in s["name"] for f in args.strategies)]
    if not selected:
        sys.exit("No matching strategies selected.")

    report = {
        "config": str(args.config),
        "weights": str(args.weights),
        "device": args.device,
        "datasets": {},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def _save(ds_key, rows):
        report["datasets"][ds_key] = rows
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    if args.davis_root.is_dir():
        davis_seqs = _load_davis_sequences(args.davis_root, args.davis_split, args.limit_seqs)
        evaluate_dataset(
            f"davis_{args.davis_split}", davis_seqs, base_cfg, args.weights,
            args.device, args.workers, args.threads_per_worker, selected,
            save_cb=lambda rows: _save("davis", rows),
        )
    else:
        print(f"DAVIS root not found at {args.davis_root}", file=sys.stderr)

    if args.votst_root is not None:
        if args.votst_root.is_dir():
            votst_seqs = _load_unified_sequences(args.votst_root, "votst", "public", args.limit_seqs)
            evaluate_dataset(
                "votst", votst_seqs, base_cfg, args.weights,
                args.device, args.workers, args.threads_per_worker, selected,
                save_cb=lambda rows: _save("votst", rows),
            )
        else:
            print(f"VOTSt root not found at {args.votst_root}", file=sys.stderr)

    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
