#!/usr/bin/env python3
"""Benchmark size, per-stage numerical fidelity, and 45-frame tracking accuracy
of palettized DeAOT-T and EfficientViT-SAM L0 Core ML models.
"""

import argparse
import json
from pathlib import Path
import time

import coremltools as ct
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "TinyMLApp"
DEMO_DIR = APP_DIR / "TrackingDemo"
PAL_DIR = Path(__file__).resolve().parent / "palettized"
REPORT_PATH = ROOT / "benchmark results" / "palettization_benchmark.json"

ALL_MODELS = (
    "DeAOTTVideoStep",
    "DeAOTTMemoryWrite",
    "DeAOTTReference",
    "EfficientViTSamL0Encoder",
    "EfficientViTSamL0Decoder",
)


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def weight_bin_bytes(path: Path) -> int:
    wb = path / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    return wb.stat().st_size if wb.is_file() else 0


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a_f) * np.linalg.norm(b_f)
    return float(np.dot(a_f, b_f) / denom) if denom > 0 else 1.0


def error_stats(ref: np.ndarray, actual: np.ndarray) -> dict:
    diff = np.abs(ref.astype(np.float64) - actual.astype(np.float64))
    return {
        "mae": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs": float(diff.max()),
        "cosine": cosine_sim(ref, actual),
        "finite": bool(np.isfinite(actual).all()),
    }


def load_mlmodel(path: Path, compute_units=ct.ComputeUnit.CPU_ONLY) -> ct.models.MLModel:
    return ct.models.MLModel(str(path), compute_units=compute_units)


# --- Exact TrackingReplay.swift / DemoEvaluation.swift operations ---

H, W = 360, 640
TH, TW = 353, 641
GH, GW = 23, 41
GRID = GH * GW
DINO_ROWS, DINO_COLS = 21, 37
REF_H, REF_W = 576, 1024
OBJ_COUNT = 3
CHANNELS = (128, 512, 512)


def bilinear_matrix(src_len: int, dst_len: int, aligned: bool) -> np.ndarray:
    mat = np.zeros((dst_len, src_len), dtype=np.float32)
    for i in range(dst_len):
        loc = i * (src_len - 1) / (dst_len - 1) if aligned else max(0.0, (i + 0.5) * src_len / dst_len - 0.5)
        base = int(loc)
        nxt = min(base + 1, src_len - 1)
        frac = loc - base
        mat[i, base] += 1.0 - frac
        mat[i, nxt] += frac
    return mat


def make_sam_mask_resizer():
    r_256_1024 = bilinear_matrix(256, 1024, aligned=False)[:REF_H]
    c_256_1024 = bilinear_matrix(256, 1024, aligned=False)[:REF_W]
    r_ref_h = bilinear_matrix(REF_H, H, aligned=False)
    c_ref_w = bilinear_matrix(REF_W, W, aligned=False)
    rows = r_ref_h @ r_256_1024  # (H, 256)
    cols_t = (c_ref_w @ c_256_1024).T  # (256, W)
    return rows, cols_t


SAM_ROWS, SAM_COLS_T = make_sam_mask_resizer()
LOGIT_ROWS_89_360 = bilinear_matrix(89, H, aligned=True)
LOGIT_COLS_161_640_T = bilinear_matrix(161, W, aligned=True).T


def resize_tracker_logits(logits_4ch: np.ndarray) -> np.ndarray:
    # logits_4ch: (4, 89, 161) -> (4, 360, 640)
    return (LOGIT_ROWS_89_360 @ logits_4ch) @ LOGIT_COLS_161_640_T


def sam_proposal_mask(logits_256: np.ndarray) -> np.ndarray:
    # (256, 256) -> (360, 640) bool
    frame = (SAM_ROWS @ logits_256) @ SAM_COLS_T
    return frame > 0.0


def nearest_resize_u8(img: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    src_h, src_w = img.shape
    rows = (np.arange(dst_h) * src_h) // dst_h
    cols = (np.arange(dst_w) * src_w) // dst_w
    return img[rows[:, None], cols[None, :]]


def make_one_hot(labels_th_tw: np.ndarray) -> np.ndarray:
    out = np.zeros((1, 11, TH, TW), dtype=np.float32)
    for cls in range(11):
        out[0, cls] = (labels_th_tw == cls).astype(np.float32)
    return out


def make_dino_cell_slices():
    ys = [(y * H // DINO_ROWS, ((y + 1) * H + DINO_ROWS - 1) // DINO_ROWS) for y in range(DINO_ROWS)]
    xs = [(x * W // DINO_COLS, ((x + 1) * W + DINO_COLS - 1) // DINO_COLS) for x in range(DINO_COLS)]
    # Precompute indicator matrix of shape (DINO_ROWS * DINO_COLS, H * W)? No, loop or block-wise slice is fast
    return ys, xs


DINO_YS, DINO_XS = make_dino_cell_slices()


def pool_descriptor(mask_hw: np.ndarray, tokens: np.ndarray) -> np.ndarray | None:
    # tokens: (777, 384)
    weights = np.empty((DINO_ROWS * DINO_COLS,), dtype=np.float32)
    idx = 0
    for y0, y1 in DINO_YS:
        row_slice = mask_hw[y0:y1]
        for x0, x1 in DINO_XS:
            area = (y1 - y0) * (x1 - x0)
            weights[idx] = float(np.count_nonzero(row_slice[:, x0:x1])) / float(area)
            idx += 1
    vec = weights @ tokens
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return (vec / norm).astype(np.float32)


def spatial_memory(parts):
    # Each part is (943, 1, C) -> (1, C, 23, 41)
    return [p[:, 0, :].T.reshape(1, c, GH, GW).copy() for p, c in zip(parts, CHANNELS)]


def slice_memory(parts, cells: np.ndarray):
    # Each part is (943, 1, C) -> (len(cells), 1, C)
    return [p[cells].copy() for p in parts]


def update_smem_bank(bank: list, frame_idx: int, descriptor: np.ndarray, features: list):
    best_idx = None
    best_score = -float("inf")
    relevance = 0.0
    for i, old in enumerate(bank):
        if old["frame"] == 0 or old["descriptor"] is None:
            continue
        cand = float(np.dot(old["descriptor"], descriptor))
        score = cand * (1.0 - 0.2 / float(frame_idx - old["frame"]))
        if score > best_score or (score == best_score and old["frame"] < bank[best_idx if best_idx is not None else i]["frame"]):
            best_idx = i
            best_score = score
            relevance = cand
    entry = {"frame": frame_idx, "descriptor": descriptor, "features": features}
    if best_idx is not None and relevance >= 0.5:
        bank[best_idx] = entry
    else:
        if len(bank) == 10:
            if best_idx is None:
                return
            bank.pop(best_idx)
        bank.insert(0, entry)


def prepare_rgb0_tracker() -> np.ndarray:
    raw = np.fromfile(DEMO_DIR / "rgb_0.bin", dtype=np.uint8).reshape(H, W, 3).astype(np.float32) / 255.0
    means = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = ((raw - means) / stds).transpose(2, 0, 1)  # (3, H, W)
    row_m = bilinear_matrix(H, TH, aligned=False)
    col_m_t = bilinear_matrix(W, TW, aligned=False).T
    resized = (row_m @ normed) @ col_m_t
    return resized[None].astype(np.float32)


def evaluate_masks(preds: np.ndarray, ref: np.ndarray) -> dict:
    # preds, ref: (44, 360, 640) uint8
    ious = []
    min_iou = 1.0
    pixel_identical_frames = 0
    per_obj_inter = [0, 0, 0]
    per_obj_union = [0, 0, 0]
    for t in range(preds.shape[0]):
        p = preds[t]
        r = ref[t]
        if np.array_equal(p, r):
            pixel_identical_frames += 1
        for obj in range(1, OBJ_COUNT + 1):
            pm = p == obj
            rm = r == obj
            inter = int(np.count_nonzero(pm & rm))
            union = int(np.count_nonzero(pm | rm))
            if union == 0:
                continue
            iou = inter / union
            ious.append(iou)
            if iou < min_iou:
                min_iou = iou
            per_obj_inter[obj - 1] += inter
            per_obj_union[obj - 1] += union
    return {
        "evaluated_frames": int(preds.shape[0]),
        "object_frame_pairs": len(ious),
        "pixel_identical_frames": pixel_identical_frames,
        "mean_object_iou": float(np.mean(ious)),
        "min_object_iou": float(min_iou),
        "per_object_global_iou": [
            per_obj_inter[i] / per_obj_union[i] if per_obj_union[i] else 1.0 for i in range(OBJ_COUNT)
        ],
    }


def run_demo_replay(model_paths: dict[str, Path], cadence: int = 1, dino_tokens_cache: dict | None = None) -> tuple[np.ndarray, dict]:
    t0 = time.time()
    tracker = load_mlmodel(model_paths["DeAOTTVideoStep"])
    writer = load_mlmodel(model_paths["DeAOTTMemoryWrite"])
    encoder = load_mlmodel(model_paths["EfficientViTSamL0Encoder"])
    decoder = load_mlmodel(model_paths["EfficientViTSamL0Decoder"])
    dino = None if (dino_tokens_cache is not None and len(dino_tokens_cache) >= 45) else load_mlmodel(model_paths["DinoV2Small"])

    initial = np.fromfile(DEMO_DIR / "labels.bin", dtype=np.uint8).reshape(H, W)
    short = [
        np.fromfile(DEMO_DIR / f"short_{n}.bin", dtype=np.float32).reshape(1, c, GH, GW)
        for n, c in zip(("k", "v", "id"), CHANNELS)
    ]

    if dino_tokens_cache is not None and 0 in dino_tokens_cache:
        tokens0 = dino_tokens_cache[0]
    else:
        dino0 = np.fromfile(DEMO_DIR / "dino_0.bin", dtype=np.float32).reshape(1, 3, DINO_ROWS * 14, DINO_COLS * 14)
        tokens0 = dino.predict({"image": dino0})["patch_tokens"][0]
        if dino_tokens_cache is not None:
            dino_tokens_cache[0] = tokens0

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
    preds = np.zeros((44, H, W), dtype=np.uint8)

    for index in range(1, 45):
        if index in (1, 10, 20, 30, 31, 40, 44):
            print(f"    frame {index}/44 ({time.time() - t0:.1f}s)", flush=True)
        if index % 30 == 0:
            memory_pending = True
        refine = (index - 1) % cadence == 0
        write_mem = refine and memory_pending
        if write_mem:
            memory_pending = False

        tracker_img = np.fromfile(DEMO_DIR / f"tracker_{index}.bin", dtype=np.float32).reshape(1, 3, TH, TW)
        step_inputs = {"image": tracker_img}
        for ci, name in enumerate(("k", "v", "id_v")):
            long_cat = np.concatenate([e["features"][ci] for b in banks for e in b], axis=0)
            step_inputs[f"long_{name}"] = long_cat
            step_inputs[f"short_{name}"] = short[ci]

        step_out = tracker.predict(step_inputs)
        logits = step_out["mask_logits"][0, : OBJ_COUNT + 1]  # (4, 89, 161)
        scores = resize_tracker_logits(logits)  # (4, 360, 640)
        coarse = np.argmax(scores, axis=0).astype(np.uint8)

        features_tokens = None
        if refine:
            if dino_tokens_cache is not None and index in dino_tokens_cache:
                tokens = dino_tokens_cache[index]
            else:
                dino_in = np.fromfile(DEMO_DIR / f"dino_{index}.bin", dtype=np.float32).reshape(
                    1, 3, DINO_ROWS * 14, DINO_COLS * 14
                )
                tokens = dino.predict({"image": dino_in})["patch_tokens"][0]
                if dino_tokens_cache is not None:
                    dino_tokens_cache[index] = tokens
            features_tokens = tokens

            objects = [obj for obj in (1, 2, 3) if np.any(coarse == obj)]
            if objects:
                masks = [coarse == obj for obj in objects]
                x_scale = REF_W / float(W)
                y_scale = REF_H / float(H)
                boxes = []
                for m in masks:
                    ys, xs = np.nonzero(m)
                    boxes.append([
                        float(xs.min()) * x_scale,
                        float(ys.min()) * y_scale,
                        float(xs.max()) * x_scale,
                        float(ys.max()) * y_scale,
                    ])
                while len(boxes) < 3:
                    boxes.append(boxes[-1])
                boxes_arr = np.asarray(boxes, dtype=np.float32)

                ref_in = np.fromfile(DEMO_DIR / f"refiner_{index}.bin", dtype=np.float32).reshape(1, 3, 512, 512)
                emb = encoder.predict({"image": ref_in})["image_embedding"]
                dec_out = decoder.predict({"image_embedding": emb, "boxes": boxes_arr})
                prop_logits = dec_out["mask_logits"]  # (3, 3, 256, 256)

                for slot, _ in enumerate(objects):
                    ref_desc = pool_descriptor(masks[slot], tokens)
                    if ref_desc is None:
                        continue
                    best_sim = 0.8
                    for cand in range(3):
                        cand_mask = sam_proposal_mask(prop_logits[slot, cand])
                        cand_desc = pool_descriptor(cand_mask, tokens)
                        if cand_desc is None:
                            continue
                        sim = float(np.dot(ref_desc, cand_desc))
                        if sim > best_sim:
                            best_sim = sim
                            masks[slot] = cand_mask

                # Overlap resolution matching TrackingReplay.swift lines 725-732
                resolved = np.zeros((H, W), dtype=np.uint8)
                claim_count = np.zeros((H, W), dtype=np.int32)
                for m in masks:
                    claim_count += m.astype(np.int32)

                # Any pixel claimed by any mask:
                # 1) if coarse[p] == obj and masks[slot][p]: winner is obj
                # 2) else highest scores[obj][p] among claiming objects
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

    pytorch_ref = np.fromfile(DEMO_DIR / f"DemoReferenceEvery{cadence}.bin", dtype=np.uint8).reshape(44, H, W)
    metrics = evaluate_masks(preds, pytorch_ref)
    metrics["elapsed_s"] = round(time.time() - t0, 2)
    return preds, metrics


def benchmark_stage_fidelity(baseline_paths: dict[str, Path], cand_paths: dict[str, Path], models_to_check: list[str]) -> dict:
    """Measure per-model numerical error on real TrackingDemo inputs vs FP32 Core ML."""
    out = {}
    initial = np.fromfile(DEMO_DIR / "labels.bin", dtype=np.uint8).reshape(H, W)
    resized_labels = nearest_resize_u8(initial, TH, TW)
    one_hot0 = make_one_hot(resized_labels)

    if "DeAOTTReference" in models_to_check:
        img0 = prepare_rgb0_tracker()
        ref_m = load_mlmodel(baseline_paths["DeAOTTReference"])
        cand_m = load_mlmodel(cand_paths["DeAOTTReference"])
        a = ref_m.predict({"image": img0, "one_hot": one_hot0})
        b = cand_m.predict({"image": img0, "one_hot": one_hot0})
        out["DeAOTTReference"] = {k: error_stats(a[k], b[k]) for k in ("key", "value", "id_value")}

    if "DeAOTTMemoryWrite" in models_to_check:
        ref_m = load_mlmodel(baseline_paths["DeAOTTMemoryWrite"])
        cand_m = load_mlmodel(cand_paths["DeAOTTMemoryWrite"])
        a = ref_m.predict({"one_hot": one_hot0})
        b = cand_m.predict({"one_hot": one_hot0})
        out["DeAOTTMemoryWrite"] = {"id_v": error_stats(a["id_v"], b["id_v"])}

    if "DeAOTTVideoStep" in models_to_check:
        img1 = np.fromfile(DEMO_DIR / "tracker_1.bin", dtype=np.float32).reshape(1, 3, TH, TW)
        step_in = {"image": img1}
        for n, c in zip(("k", "v", "id"), CHANNELS):
            key_name = "id_v" if n == "id" else n
            step_in[f"long_{key_name}"] = np.concatenate(
                [np.fromfile(DEMO_DIR / f"seed_{obj}_{n}.bin", dtype=np.float32).reshape(-1, 1, c) for obj in range(4)],
                axis=0,
            )
            step_in[f"short_{key_name}"] = np.fromfile(DEMO_DIR / f"short_{n}.bin", dtype=np.float32).reshape(1, c, GH, GW)
        ref_m = load_mlmodel(baseline_paths["DeAOTTVideoStep"])
        cand_m = load_mlmodel(cand_paths["DeAOTTVideoStep"])
        a = ref_m.predict(step_in)
        b = cand_m.predict(step_in)
        res = {k: error_stats(a[k], b[k]) for k in ("mask_logits", "current_k", "current_v")}
        mask_a = np.argmax(resize_tracker_logits(a["mask_logits"][0, :4]), axis=0)
        mask_b = np.argmax(resize_tracker_logits(b["mask_logits"][0, :4]), axis=0)
        ious = []
        for obj in (1, 2, 3):
            u = np.count_nonzero((mask_a == obj) | (mask_b == obj))
            if u:
                ious.append(np.count_nonzero((mask_a == obj) & (mask_b == obj)) / u)
        res["frame1_coarse_mask_iou_vs_fp32"] = float(np.mean(ious))
        out["DeAOTTVideoStep"] = res

    if "EfficientViTSamL0Encoder" in models_to_check or "EfficientViTSamL0Decoder" in models_to_check:
        # Evaluate across 5 sampled demo frames (1, 10, 20, 30, 40)
        ref_enc = load_mlmodel(baseline_paths["EfficientViTSamL0Encoder"])
        ref_dec = load_mlmodel(baseline_paths["EfficientViTSamL0Decoder"])
        cand_enc = load_mlmodel(cand_paths["EfficientViTSamL0Encoder"]) if "EfficientViTSamL0Encoder" in models_to_check else ref_enc
        cand_dec = load_mlmodel(cand_paths["EfficientViTSamL0Decoder"]) if "EfficientViTSamL0Decoder" in models_to_check else ref_dec
        pt_ref = np.fromfile(DEMO_DIR / "DemoReferenceEvery1.bin", dtype=np.uint8).reshape(44, H, W)

        enc_cos, enc_mae = [], []
        dec_mae, dec_cos, sam_ious = [], [], []
        for idx in (1, 10, 20, 30, 40):
            ref_in = np.fromfile(DEMO_DIR / f"refiner_{idx}.bin", dtype=np.float32).reshape(1, 3, 512, 512)
            labels = pt_ref[idx - 1]
            boxes = []
            for obj in (1, 2, 3):
                ys, xs = np.nonzero(labels == obj)
                if len(xs):
                    boxes.append([xs.min() * (REF_W / W), ys.min() * (REF_H / H), xs.max() * (REF_W / W), ys.max() * (REF_H / H)])
            while len(boxes) < 3:
                boxes.append(boxes[-1])
            boxes_arr = np.asarray(boxes, dtype=np.float32)

            emb_ref = ref_enc.predict({"image": ref_in})["image_embedding"]
            emb_cand = cand_enc.predict({"image": ref_in})["image_embedding"]
            if "EfficientViTSamL0Encoder" in models_to_check:
                es = error_stats(emb_ref, emb_cand)
                enc_cos.append(es["cosine"])
                enc_mae.append(es["mae"])

            dec_ref = ref_dec.predict({"image_embedding": emb_ref, "boxes": boxes_arr})
            dec_cand = cand_dec.predict({"image_embedding": emb_cand, "boxes": boxes_arr})
            ds = error_stats(dec_ref["mask_logits"], dec_cand["mask_logits"])
            dec_mae.append(ds["mae"])
            dec_cos.append(ds["cosine"])
            for slot in range(3):
                best_ref = int(np.argmax(dec_ref["iou_scores"][slot]))
                best_cand = int(np.argmax(dec_cand["iou_scores"][slot]))
                m_ref = sam_proposal_mask(dec_ref["mask_logits"][slot, best_ref])
                m_cand = sam_proposal_mask(dec_cand["mask_logits"][slot, best_cand])
                u = np.count_nonzero(m_ref | m_cand)
                if u:
                    sam_ious.append(np.count_nonzero(m_ref & m_cand) / u)

        if "EfficientViTSamL0Encoder" in models_to_check:
            out["EfficientViTSamL0Encoder"] = {
                "mean_embedding_cosine": float(np.mean(enc_cos)),
                "mean_embedding_mae": float(np.mean(enc_mae)),
            }
        out["EfficientViTSamL0_paired"] = {
            "mean_mask_logits_mae": float(np.mean(dec_mae)),
            "mean_mask_logits_cosine": float(np.mean(dec_cos)),
            "mean_standalone_mask_iou_vs_fp32": float(np.mean(sam_ious)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--variants", nargs="*", default=None, help="Subdirectory names under palettized/")
    parser.add_argument("--cadence", type=int, default=1, choices=[1, 3])
    args = parser.parse_args()

    baseline_paths = {name: APP_DIR / f"{name}_FP32.mlpackage" for name in (*ALL_MODELS, "DinoV2Small")}
    dino_cache: dict = {}

    print("Running baseline FP32 45-frame TrackingDemo replay...", flush=True)
    fp32_preds, fp32_metrics = run_demo_replay(baseline_paths, cadence=args.cadence, dino_tokens_cache=dino_cache)
    print(f"Baseline FP32 vs PyTorch: meanIoU={fp32_metrics['mean_object_iou']:.6f}, "
          f"minIoU={fp32_metrics['min_object_iou']:.6f}, "
          f"identical={fp32_metrics['pixel_identical_frames']}/44, "
          f"time={fp32_metrics['elapsed_s']}s", flush=True)

    baseline_sizes = {
        name: {
            "total_bytes": dir_size_bytes(baseline_paths[name]),
            "weight_bytes": weight_bin_bytes(baseline_paths[name]),
        }
        for name in ALL_MODELS
    }

    report = {
        "cadence": args.cadence,
        "baseline_fp32": {
            "sizes": baseline_sizes,
            "total_bytes": sum(v["total_bytes"] for v in baseline_sizes.values()),
            "vs_pytorch": fp32_metrics,
        },
        "experiments": [],
    }

    if args.baseline_only:
        print(json.dumps(report, indent=2))
        return

    variant_dirs = sorted(
        [d for d in PAL_DIR.iterdir() if d.is_dir()] if args.variants is None
        else [PAL_DIR / v for v in args.variants]
    )

    for vdir in variant_dirs:
        tag = vdir.name
        available = {
            name: vdir / f"{name}_{tag}.mlpackage"
            for name in ALL_MODELS
            if (vdir / f"{name}_{tag}.mlpackage").exists()
        }
        if not available:
            continue

        deaot_available = [m for m in ("DeAOTTVideoStep", "DeAOTTMemoryWrite", "DeAOTTReference") if m in available]
        sam_available = [m for m in ("EfficientViTSamL0Encoder", "EfficientViTSamL0Decoder") if m in available]

        print(f"\n=== Variant: {tag} ===", flush=True)
        sizes = {
            name: {
                "total_bytes": dir_size_bytes(path),
                "weight_bytes": weight_bin_bytes(path),
                "compression_ratio": round(baseline_sizes[name]["total_bytes"] / max(1, dir_size_bytes(path)), 3),
            }
            for name, path in available.items()
        }
        for name, s in sizes.items():
            print(f"  Size {name}: {baseline_sizes[name]['total_bytes']/1e6:.2f} -> {s['total_bytes']/1e6:.2f} MB ({s['compression_ratio']}x)", flush=True)

        stage_fid = benchmark_stage_fidelity(baseline_paths, {**baseline_paths, **available}, list(available.keys()))

        sub_runs = []
        combos = []
        if deaot_available:
            combos.append(("deaot_only", deaot_available))
        if sam_available:
            combos.append(("sam_only", sam_available))
        if deaot_available and sam_available:
            combos.append(("deaot_plus_sam", deaot_available + sam_available))

        for label, group in combos:
            paths = dict(baseline_paths)
            for m in group:
                paths[m] = available[m]
            preds, vs_pt = run_demo_replay(paths, cadence=args.cadence, dino_tokens_cache=dino_cache)
            vs_fp32 = evaluate_masks(preds, fp32_preds)
            print(f"  [{label}] vs PyTorch meanIoU={vs_pt['mean_object_iou']:.6f} minIoU={vs_pt['min_object_iou']:.6f} | "
                  f"vs FP32 meanIoU={vs_fp32['mean_object_iou']:.6f} identical={vs_fp32['pixel_identical_frames']}/44 "
                  f"({vs_pt['elapsed_s']}s)", flush=True)
            sub_runs.append({
                "scope": label,
                "palettized_models": group,
                "total_5model_bytes": sum(
                    sizes[m]["total_bytes"] if m in group else baseline_sizes[m]["total_bytes"]
                    for m in ALL_MODELS
                ),
                "vs_pytorch": vs_pt,
                "vs_fp32_coreml": vs_fp32,
            })

        report["experiments"].append({
            "tag": tag,
            "sizes": sizes,
            "stage_fidelity": stage_fid,
            "end_to_end": sub_runs,
        })

    if REPORT_PATH.exists() and args.variants is not None:
        existing = json.loads(REPORT_PATH.read_text())
        merged = {e["tag"]: e for e in existing.get("experiments", [])}
        for e in report["experiments"]:
            merged[e["tag"]] = e
        report["experiments"] = list(merged.values())

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved benchmark report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
