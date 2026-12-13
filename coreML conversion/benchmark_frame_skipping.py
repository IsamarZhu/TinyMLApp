#!/usr/bin/env python3
"""Benchmark frame-skipping and adaptive refinement scheduling strategies
on TinyMLApp's 45-frame TrackingDemo clip, and project iPhone latency using
measured per-stage timings from TinyMLApp/benchmark results/.
"""

import argparse
import json
from pathlib import Path
import time

import coremltools as ct
import numpy as np

from benchmark_palettized import (
    APP_DIR,
    CHANNELS,
    DEMO_DIR,
    DINO_COLS,
    DINO_ROWS,
    GH,
    GW,
    H,
    OBJ_COUNT,
    REF_H,
    REF_W,
    TH,
    TW,
    W,
    evaluate_masks,
    load_mlmodel,
    make_one_hot,
    nearest_resize_u8,
    pool_descriptor,
    resize_tracker_logits,
    sam_proposal_mask,
    slice_memory,
    spatial_memory,
    update_smem_bank,
)

PAL_DIR = Path(__file__).resolve().parent / "palettized"
REPORT_PATH = Path(__file__).resolve().parents[1] / "benchmark results" / "frame_skipping_benchmark.json"

# Measured per-frame stage medians (ms) from TinyMLApp/benchmark results/iphone17promax/fp16_all_compute.json
# Split into tracker-only base cost vs refinement cost (DINO + SAM Encoder + SAM Decoder + Swift pooling/resize).
IPHONE17_FP16_ALL = {
    "tracker_base_ms": 19.0219 + 4.0478 + 1.7030 + 1.2611 + 2.1831 + 1.2536 + 0.0100,  # ~29.48 ms
    "dino_ms": 16.0153 + 0.0290,  # ~16.04 ms
    "sam_ms": 37.0062 + 7.2146,   # ~44.22 ms
    "refine_swift_ms": 18.3754,   # pooling + SAMMaskResize + overlap (3 objects)
    "smem_swift_ms": 1.6897,      # frame 30 only
}


def tracker_confidence(raw_logits_4ch: np.ndarray) -> tuple[float | None, frozenset[int]]:
    """Compute min-over-present-objects mean softmax probability inside each object's argmax mask.
    Matches LightHQ-SMem hqsmem/tracker.py::_confidence on the 89x161 (~4x subsampled) logit grid.
    """
    # raw_logits_4ch: (4, 89, 161)
    shifted = raw_logits_4ch - raw_logits_4ch.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    prob = exp / exp.sum(axis=0, keepdims=True)
    lab = np.argmax(prob, axis=0)
    present = frozenset(int(i) for i in np.unique(lab) if i != 0)
    confs = []
    for obj_id in present:
        mask = lab == obj_id
        if np.any(mask):
            confs.append(float(prob[obj_id][mask].mean()))
    return (min(confs) if confs else None), present


def run_schedule(
    models: dict,
    *,
    name: str,
    trigger: str,
    interval: int,
    skipped_policy: str = "tracker_only",
    conf_threshold: float = 0.90,
    iou_threshold: float = 0.59,
    dino_cache: dict,
    sam_cache: dict,
) -> dict:
    t0 = time.time()
    tracker = models["tracker"]
    writer = models["writer"]
    encoder = models["encoder"]
    decoder = models["decoder"]
    dino = models["dino"]

    initial = np.fromfile(DEMO_DIR / "labels.bin", dtype=np.uint8).reshape(H, W)
    short = [
        np.fromfile(DEMO_DIR / f"short_{n}.bin", dtype=np.float32).reshape(1, c, GH, GW)
        for n, c in zip(("k", "v", "id"), CHANNELS)
    ]

    if 0 not in dino_cache:
        dino0 = np.fromfile(DEMO_DIR / "dino_0.bin", dtype=np.float32).reshape(1, 3, DINO_ROWS * 14, DINO_COLS * 14)
        dino_cache[0] = dino.predict({"image": dino0})["patch_tokens"][0]
    tokens0 = dino_cache[0]

    banks = []
    for obj in range(OBJ_COUNT + 1):
        feats = [
            np.fromfile(DEMO_DIR / f"seed_{obj}_{n}.bin", dtype=np.float32).reshape(-1, 1, c)
            for n, c in zip(("k", "v", "id"), CHANNELS)
        ]
        banks.append([{
            "frame": 0,
            "descriptor": pool_descriptor(initial == obj, tokens0),
            "features": feats,
        }])

    recent = [short]
    memory_pending = False
    last_dino_frame = 0
    prev_present = frozenset(int(i) for i in np.unique(initial) if i != 0)
    preds = np.zeros((44, H, W), dtype=np.uint8)

    dino_calls = 0
    sam_calls = 0
    accepted_proposals = 0
    total_prompts = 0
    confidences = []
    trigger_reasons = {}
    per_frame_latencies_ms = []

    for index in range(1, 45):
        if index % 30 == 0:
            memory_pending = True

        tracker_img = np.fromfile(DEMO_DIR / f"tracker_{index}.bin", dtype=np.float32).reshape(1, 3, TH, TW)
        step_inputs = {"image": tracker_img}
        for ci, key in enumerate(("k", "v", "id_v")):
            step_inputs[f"long_{key}"] = np.concatenate([e["features"][ci] for b in banks for e in b], axis=0)
            step_inputs[f"short_{key}"] = short[ci]

        step_out = tracker.predict(step_inputs)
        raw_logits = step_out["mask_logits"][0, : OBJ_COUNT + 1]  # (4, 89, 161)
        min_conf, grid_present = tracker_confidence(raw_logits)
        if min_conf is not None:
            confidences.append(min_conf)

        scores = resize_tracker_logits(raw_logits)
        coarse = np.argmax(scores, axis=0).astype(np.uint8)
        coarse_present = frozenset(int(i) for i in np.unique(coarse) if i != 0)
        ids_changed = coarse_present != prev_present
        prev_present = coarse_present

        # Decide DINO + SAM schedule
        reason = None
        if trigger == "interval":
            dino_due = (index - 1) % interval == 0
            reason = "interval" if dino_due else None
        elif trigger == "never":
            dino_due = False
        elif trigger == "smem_only":
            dino_due = memory_pending
            reason = "memory_write" if dino_due else None
        elif trigger == "confidence":
            if memory_pending:
                dino_due, reason = True, "memory_write"
            elif ids_changed:
                dino_due, reason = True, "objects_changed"
            elif min_conf is not None and min_conf < conf_threshold:
                dino_due, reason = True, "low_confidence"
            elif index - last_dino_frame >= interval:
                dino_due, reason = True, "max_interval"
            else:
                dino_due = False
        else:
            raise ValueError(trigger)

        if reason:
            trigger_reasons[reason] = trigger_reasons.get(reason, 0) + 1
        if dino_due:
            last_dino_frame = index

        write_mem = dino_due and memory_pending
        if write_mem:
            memory_pending = False

        run_sam = dino_due or (skipped_policy == "iou_sam")
        features_tokens = None

        if dino_due:
            if index not in dino_cache:
                dino_in = np.fromfile(DEMO_DIR / f"dino_{index}.bin", dtype=np.float32).reshape(
                    1, 3, DINO_ROWS * 14, DINO_COLS * 14
                )
                dino_cache[index] = dino.predict({"image": dino_in})["patch_tokens"][0]
            features_tokens = dino_cache[index]
            dino_calls += 1

        if run_sam:
            objects = [obj for obj in (1, 2, 3) if np.any(coarse == obj)]
            if objects:
                sam_calls += 1
                masks = [coarse == obj for obj in objects]
                x_scale, y_scale = REF_W / float(W), REF_H / float(H)
                boxes = []
                for m in masks:
                    ys, xs = np.nonzero(m)
                    boxes.append([
                        float(xs.min()) * x_scale, float(ys.min()) * y_scale,
                        float(xs.max()) * x_scale, float(ys.max()) * y_scale,
                    ])
                while len(boxes) < 3:
                    boxes.append(boxes[-1])
                boxes_arr = np.asarray(boxes, dtype=np.float32)

                if index not in sam_cache:
                    ref_in = np.fromfile(DEMO_DIR / f"refiner_{index}.bin", dtype=np.float32).reshape(1, 3, 512, 512)
                    sam_cache[index] = encoder.predict({"image": ref_in})["image_embedding"]
                emb = sam_cache[index]
                prop_logits = decoder.predict({"image_embedding": emb, "boxes": boxes_arr})["mask_logits"]

                for slot, _ in enumerate(objects):
                    total_prompts += 1
                    if dino_due and features_tokens is not None:
                        ref_desc = pool_descriptor(masks[slot], features_tokens)
                        if ref_desc is None:
                            continue
                        best_sim = 0.8
                        best_mask = None
                        for cand in range(3):
                            cand_mask = sam_proposal_mask(prop_logits[slot, cand])
                            cand_desc = pool_descriptor(cand_mask, features_tokens)
                            if cand_desc is None:
                                continue
                            sim = float(np.dot(ref_desc, cand_desc))
                            if sim > best_sim:
                                best_sim = sim
                                best_mask = cand_mask
                        if best_mask is not None:
                            masks[slot] = best_mask
                            accepted_proposals += 1
                    else:
                        # iou_sam fallback gate
                        best_iou = -1.0
                        best_mask = None
                        coarse_m = masks[slot]
                        for cand in range(3):
                            cand_mask = sam_proposal_mask(prop_logits[slot, cand])
                            inter = np.count_nonzero(coarse_m & cand_mask)
                            union = np.count_nonzero(coarse_m | cand_mask)
                            iou = inter / union if union else 0.0
                            if iou > best_iou:
                                best_iou = iou
                                best_mask = cand_mask
                        if best_mask is not None and best_iou >= iou_threshold:
                            masks[slot] = best_mask
                            accepted_proposals += 1

                resolved = np.zeros((H, W), dtype=np.uint8)
                claim_count = np.zeros((H, W), dtype=np.int32)
                for m in masks:
                    claim_count += m.astype(np.int32)
                claimed = claim_count > 0
                best_score = np.full((H, W), -np.inf, dtype=np.float32)
                locked = np.zeros((H, W), dtype=bool)
                for slot, obj in enumerate(objects):
                    m = masks[slot]
                    lock_here = m & (coarse == obj)
                    resolved[lock_here] = obj
                    locked |= lock_here
                    elig = m & (~locked)
                    better = elig & (scores[obj] > best_score)
                    resolved[better] = obj
                    best_score[better] = scores[obj][better]
                labels = np.where(claimed, resolved, np.uint8(0))
            else:
                labels = coarse
        else:
            labels = coarse

        preds[index - 1] = labels

        resized_labels = nearest_resize_u8(labels, TH, TW)
        one_hot = make_one_hot(resized_labels)
        written = writer.predict({"one_hot": one_hot})["id_v"]
        current = [step_out["current_k"], step_out["current_v"], written]
        recent.append(spatial_memory(current))
        if len(recent) > 2:
            recent.pop(0)
        short = recent[0]

        if write_mem and features_tokens is not None:
            grid_labels = nearest_resize_u8(resized_labels, GH, GW).ravel()
            for obj in range(OBJ_COUNT + 1):
                cells = np.flatnonzero(grid_labels == obj)
                if len(cells) == 0:
                    continue
                vec = pool_descriptor(labels == obj, features_tokens)
                if vec is None:
                    continue
                update_smem_bank(banks[obj], index, vec, slice_memory(current, cells))

        # Project iPhone 17 Pro Max FP16+All compute latency from measured stage medians
        frame_ms = IPHONE17_FP16_ALL["tracker_base_ms"]
        if dino_due:
            frame_ms += IPHONE17_FP16_ALL["dino_ms"]
        if run_sam:
            frame_ms += IPHONE17_FP16_ALL["sam_ms"] + (IPHONE17_FP16_ALL["refine_swift_ms"] if dino_due else 6.0)
        if write_mem:
            frame_ms += IPHONE17_FP16_ALL["smem_swift_ms"]
        per_frame_latencies_ms.append(frame_ms)

    ref_every1 = np.fromfile(DEMO_DIR / "DemoReferenceEvery1.bin", dtype=np.uint8).reshape(44, H, W)
    vs_pt1 = evaluate_masks(preds, ref_every1)
    proj_mean_ms = float(np.mean(per_frame_latencies_ms))
    proj_median_ms = float(np.median(per_frame_latencies_ms))
    return {
        "name": name,
        "trigger": trigger,
        "interval": interval,
        "skipped_policy": skipped_policy,
        "conf_threshold": conf_threshold if trigger == "confidence" else None,
        "dino_calls": dino_calls,
        "sam_calls": sam_calls,
        "refine_rate": round(sam_calls / 44.0, 3),
        "accepted_proposals": f"{accepted_proposals}/{total_prompts}",
        "trigger_reasons": trigger_reasons,
        "confidence_quantiles": {
            "min": float(min(confidences)),
            "p10": float(np.quantile(confidences, 0.10)),
            "p50": float(np.quantile(confidences, 0.50)),
            "p90": float(np.quantile(confidences, 0.90)),
            "max": float(max(confidences)),
        },
        "vs_pytorch_every1": vs_pt1,
        "projected_iphone17_fp16_all": {
            "mean_ms": round(proj_mean_ms, 2),
            "median_ms": round(proj_median_ms, 2),
            "effective_fps": round(1000.0 / proj_mean_ms, 2),
        },
        "eval_elapsed_s": round(time.time() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selective-6bit", action="store_true", help="Also evaluate selective_6bit palettized models")
    args = parser.parse_args()

    fp32_models = {
        "tracker": load_mlmodel(APP_DIR / "DeAOTTVideoStep_FP32.mlpackage"),
        "writer": load_mlmodel(APP_DIR / "DeAOTTMemoryWrite_FP32.mlpackage"),
        "encoder": load_mlmodel(APP_DIR / "EfficientViTSamL0Encoder_FP32.mlpackage"),
        "decoder": load_mlmodel(APP_DIR / "EfficientViTSamL0Decoder_FP32.mlpackage"),
        "dino": load_mlmodel(APP_DIR / "DinoV2Small_FP32.mlpackage"),
    }

    dino_cache: dict = {}
    sam_cache: dict = {}

    schedules = [
        dict(name="every_1 (baseline)", trigger="interval", interval=1, skipped_policy="tracker_only"),
        dict(name="every_2", trigger="interval", interval=2, skipped_policy="tracker_only"),
        dict(name="every_3 (current app)", trigger="interval", interval=3, skipped_policy="tracker_only"),
        dict(name="every_5", trigger="interval", interval=5, skipped_policy="tracker_only"),
        dict(name="every_10", trigger="interval", interval=10, skipped_policy="tracker_only"),
        dict(name="smem_only (frame 30)", trigger="smem_only", interval=30, skipped_policy="tracker_only"),
        dict(name="tracker_only (no SAM/DINO)", trigger="never", interval=999, skipped_policy="tracker_only"),
        dict(name="every_3 + iou_sam", trigger="interval", interval=3, skipped_policy="iou_sam"),
        dict(name="every_5 + iou_sam", trigger="interval", interval=5, skipped_policy="iou_sam"),
        dict(name="conf<0.90 max=10", trigger="confidence", interval=10, conf_threshold=0.90),
        dict(name="conf<0.93 max=10", trigger="confidence", interval=10, conf_threshold=0.93),
        dict(name="conf<0.95 max=10", trigger="confidence", interval=10, conf_threshold=0.95),
        dict(name="conf<0.93 max=15", trigger="confidence", interval=15, conf_threshold=0.93),
    ]

    results = []
    for cfg in schedules:
        res = run_schedule(fp32_models, dino_cache=dino_cache, sam_cache=sam_cache, **cfg)
        pt = res["vs_pytorch_every1"]
        proj = res["projected_iphone17_fp16_all"]
        print(
            f"{res['name']:26s} | dino={res['dino_calls']:2d}/44 sam={res['sam_calls']:2d}/44 | "
            f"meanIoU={pt['mean_object_iou']:.6f} minIoU={pt['min_object_iou']:.6f} | "
            f"proj_iP17={proj['mean_ms']:5.1f}ms ({proj['effective_fps']:4.1f} FPS) [{res['eval_elapsed_s']}s]",
            flush=True,
        )
        results.append({"model_set": "fp32", **res})

    if args.selective_6bit:
        sdir = PAL_DIR / "selective_6bit"
        s6_models = {
            "tracker": load_mlmodel(sdir / "DeAOTTVideoStep_selective_6bit.mlpackage"),
            "writer": load_mlmodel(sdir / "DeAOTTMemoryWrite_selective_6bit.mlpackage"),
            "encoder": load_mlmodel(sdir / "EfficientViTSamL0Encoder_selective_6bit.mlpackage"),
            "decoder": load_mlmodel(sdir / "EfficientViTSamL0Decoder_selective_6bit.mlpackage"),
            "dino": fp32_models["dino"],
        }
        s6_sam_cache: dict = {}
        for cfg in [
            dict(name="every_1 (sel6bit)", trigger="interval", interval=1, skipped_policy="tracker_only"),
            dict(name="every_3 (sel6bit)", trigger="interval", interval=3, skipped_policy="tracker_only"),
            dict(name="every_5 (sel6bit)", trigger="interval", interval=5, skipped_policy="tracker_only"),
            dict(name="conf<0.93 max=10 (sel6bit)", trigger="confidence", interval=10, conf_threshold=0.93),
        ]:
            res = run_schedule(s6_models, dino_cache=dino_cache, sam_cache=s6_sam_cache, **cfg)
            pt = res["vs_pytorch_every1"]
            proj = res["projected_iphone17_fp16_all"]
            print(
                f"{res['name']:26s} | dino={res['dino_calls']:2d}/44 sam={res['sam_calls']:2d}/44 | "
                f"meanIoU={pt['mean_object_iou']:.6f} minIoU={pt['min_object_iou']:.6f} | "
                f"proj_iP17={proj['mean_ms']:5.1f}ms ({proj['effective_fps']:4.1f} FPS) [{res['eval_elapsed_s']}s]",
                flush=True,
            )
            results.append({"model_set": "selective_6bit", **res})

    REPORT_PATH.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
