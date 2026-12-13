#!/usr/bin/env python3
"""Palettize TinyMLApp's DeAOT-T and EfficientViT-SAM L0 Core ML packages.

Examples:
    python palettize_models.py --bits 8 6 4
    python palettize_models.py --bits 4 --granularity per_grouped_channel --group-size 32
    python palettize_models.py --bits 4 --fp16
"""

import argparse
import json
from pathlib import Path
import time

import coremltools as ct
from coremltools.converters.mil.frontend.milproto.load import load as load_milproto
import coremltools.optimize.coreml as cto
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "TinyMLApp"
OUT_ROOT = Path(__file__).resolve().parent / "palettized"

DEAOT_MODELS = (
    "DeAOTTVideoStep",
    "DeAOTTMemoryWrite",
    "DeAOTTReference",
)
SAM_MODELS = (
    "EfficientViTSamL0Encoder",
    "EfficientViTSamL0Decoder",
)
ALL_MODELS = DEAOT_MODELS + SAM_MODELS

# EfficientViT-SAM L0 encoder loses severe accuracy in FP16 compute precision,
# so keep its compute precision in FP32 even when FP16 is requested for others.
FP16_SKIP = {"EfficientViTSamL0Encoder"}


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def weight_bin_bytes(path: Path) -> int:
    wb = path / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    return wb.stat().st_size if wb.is_file() else 0


def prepare_base_model(source: Path, *, use_fp16: bool, ios18: bool) -> ct.models.MLModel:
    """Load an FP32 MLModel, optionally converting to FP16 or targeting iOS 18."""
    fp32 = ct.models.MLModel(str(source), skip_model_load=True)
    spec = fp32.get_spec()
    need_reconvert = use_fp16 or (ios18 and spec.specificationVersion < 9)
    if not need_reconvert:
        return fp32

    program = load_milproto(spec, spec.specificationVersion, fp32.weights_dir)
    precision = ct.precision.FLOAT16 if use_fp16 else ct.precision.FLOAT32
    target = ct.target.iOS18 if ios18 else ct.target.iOS17
    reconverted = ct.convert(
        program,
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=target,
        skip_model_load=True,
    )
    converted_spec = reconverted.get_spec()
    converted_spec.description.CopyFrom(spec.description)
    return ct.models.MLModel(converted_spec, weights_dir=reconverted.weights_dir, skip_model_load=True)


def build_selective_op_configs(
    base_model: ct.models.MLModel,
    model_stem: str,
    *,
    preset: str,
    workers: int,
) -> tuple[int, dict]:
    """Return (global_nbits, op_name_configs) for outlier-aware mixed-bit palettization."""
    spec = base_model.get_spec()
    prog = load_milproto(spec, spec.specificationVersion, base_model.weights_dir)
    func = next(iter(prog.functions.values()))

    consts = []
    for op in func.operations:
        if (
            op.op_type == "const"
            and isinstance(op.val.val, np.ndarray)
            and op.val.val.size > 2048
            and np.issubdtype(op.val.val.dtype, np.floating)
        ):
            v = op.val.val
            c_types = tuple(sorted(set(c.op_type for c in op.outputs[0].child_ops)))
            consts.append((op.name, v.shape, v.ndim, v.size, float(v.max() - v.min()), c_types))

    base_bits = 6 if preset == "selective_6bit" else 4
    op_cfg: dict = {}

    if model_stem == "DeAOTTVideoStep":
        # Keep non-conv/linear constants, 1D biases, local-attention table, and early 24-ch MobileNet convs in FP32,
        # except constant-zero scatter buffers (range == 0) which palettize losslessly at 1-bit.
        for name, shape, ndim, _, rng, c_types in consts:
            is_conv_linear = any(t in ("conv", "linear", "matmul") for t in c_types)
            if rng == 0.0:
                op_cfg[name] = cto.OpPalettizerConfig(mode="kmeans", nbits=1, num_kmeans_workers=1)
            elif ndim < 2 or not is_conv_linear or (shape[0] % 32 != 0):
                op_cfg[name] = None
        return base_bits, op_cfg

    if model_stem in ("DeAOTTMemoryWrite", "DeAOTTReference"):
        for name, _, ndim, _, _, c_types in consts:
            is_conv_linear = any(t in ("conv", "linear", "matmul") for t in c_types)
            if ndim < 2 or not is_conv_linear:
                op_cfg[name] = None
        return base_bits, op_cfg

    if model_stem == "EfficientViTSamL0Encoder":
        # Early MIL-folded backbone convs (const_22..const_40, indices 43..52) and fused-BN outliers
        # (wide weight range) require higher precision to avoid crushing small-magnitude channels.
        early_names = {c[0] for c in consts[43:53]}
        fp32_range = 15.0 if preset == "selective_6bit" else 10.0
        for name, _, ndim, _, rng, _ in consts:
            if ndim < 2 or rng > fp32_range:
                op_cfg[name] = None
            elif rng > 3.0 or name in early_names:
                op_cfg[name] = cto.OpPalettizerConfig(mode="kmeans", nbits=8, num_kmeans_workers=workers)
        return base_bits, op_cfg

    if model_stem == "EfficientViTSamL0Decoder":
        # Positional/prompt constants (key_pe, dense_prompt_embeddings) get 8-bit; conv/linear get 6-bit
        # (4-bit decoder degrades mask boundary logits heavily).
        for name, _, ndim, _, _, c_types in consts:
            is_conv_linear = any(t in ("conv", "linear", "matmul") for t in c_types)
            if ndim < 2:
                op_cfg[name] = None
            elif not is_conv_linear:
                op_cfg[name] = cto.OpPalettizerConfig(mode="kmeans", nbits=8, num_kmeans_workers=workers)
        return 6, op_cfg

    return base_bits, op_cfg


def palettize_one(
    source: Path,
    destination: Path,
    *,
    nbits: int,
    mode: str = "kmeans",
    granularity: str = "per_tensor",
    group_size: int = 32,
    use_fp16: bool = False,
    preset: str | None = None,
    workers: int = 4,
    weight_threshold: int = 2048,
) -> dict:
    t0 = time.time()
    ios18 = granularity == "per_grouped_channel"
    model_stem = source.name.removesuffix("_FP32.mlpackage")
    effective_fp16 = use_fp16 and (model_stem not in FP16_SKIP)

    base_model = prepare_base_model(source, use_fp16=effective_fp16, ios18=ios18)
    orig_spec = base_model.get_spec()

    op_name_configs = None
    if preset is not None:
        nbits, op_name_configs = build_selective_op_configs(
            base_model, model_stem, preset=preset, workers=workers
        )

    op_cfg_kwargs = dict(
        mode=mode,
        nbits=nbits,
        granularity=granularity,
        num_kmeans_workers=workers,
        weight_threshold=weight_threshold,
    )
    if granularity == "per_grouped_channel":
        op_cfg_kwargs["group_size"] = group_size

    config = cto.OptimizationConfig(
        global_config=cto.OpPalettizerConfig(**op_cfg_kwargs),
        op_name_configs=op_name_configs,
    )

    # Work around coremltools caching a closed multiprocessing pool on the graph pass class.
    from coremltools.optimize.coreml import _quantization_passes as _qp
    if hasattr(_qp.palettize_weights, "_compress_pool"):
        _qp.palettize_weights._compress_pool = None

    compressed = cto.palettize_weights(base_model, config)
    if hasattr(_qp.palettize_weights, "_compress_pool") and _qp.palettize_weights._compress_pool is not None:
        try:
            _qp.palettize_weights._compress_pool.close()
            _qp.palettize_weights._compress_pool.join()
        except Exception:
            pass
        _qp.palettize_weights._compress_pool = None

    spec = compressed.get_spec()
    spec.description.CopyFrom(orig_spec.description)
    spec.description.metadata.userDefined["palettization_nbits"] = str(nbits)
    spec.description.metadata.userDefined["palettization_mode"] = mode
    spec.description.metadata.userDefined["palettization_granularity"] = granularity
    if granularity == "per_grouped_channel":
        spec.description.metadata.userDefined["palettization_group_size"] = str(group_size)
    spec.description.metadata.userDefined["precision"] = "FP16" if effective_fp16 else "FP32"

    destination.parent.mkdir(parents=True, exist_ok=True)
    ct.models.MLModel(spec, weights_dir=compressed.weights_dir, skip_model_load=True).save(str(destination))

    elapsed = round(time.time() - t0, 2)
    orig_bytes = dir_size_bytes(source)
    comp_bytes = dir_size_bytes(destination)
    return {
        "model": model_stem,
        "source": str(source),
        "destination": str(destination),
        "precision": "FP16" if effective_fp16 else "FP32",
        "nbits": nbits,
        "mode": mode,
        "granularity": granularity,
        "group_size": group_size if granularity == "per_grouped_channel" else None,
        "orig_bytes": orig_bytes,
        "orig_weight_bytes": weight_bin_bytes(source),
        "palettized_bytes": comp_bytes,
        "palettized_weight_bytes": weight_bin_bytes(destination),
        "compression_ratio": round(orig_bytes / max(1, comp_bytes), 3),
        "seconds": elapsed,
    }


def variant_tag(nbits: int, granularity: str, group_size: int, use_fp16: bool, mode: str) -> str:
    prec = "fp16" if use_fp16 else "fp32"
    gran = f"pgc{group_size}" if granularity == "per_grouped_channel" else "pt"
    return f"{prec}_{mode}_{nbits}bit_{gran}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bits", type=int, nargs="+", default=[8, 6, 4, 2])
    parser.add_argument("--mode", default="kmeans", choices=["kmeans", "uniform"])
    parser.add_argument("--granularity", default="per_tensor", choices=["per_tensor", "per_grouped_channel"])
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--fp16", action="store_true", help="Convert eligible models to FP16 before palettization")
    parser.add_argument("--preset", default=None, choices=["selective_6bit", "selective_4bit"],
                        help="Run an outlier-aware mixed-bit selective preset instead of uniform --bits")
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    runs = [(4 if args.preset == "selective_4bit" else 6, args.preset)] if args.preset else [(b, None) for b in args.bits]

    results = []
    for nbits, preset in runs:
        tag = preset if preset else variant_tag(nbits, args.granularity, args.group_size, args.fp16, args.mode)
        variant_dir = args.out_dir / tag
        variant_dir.mkdir(parents=True, exist_ok=True)
        for model_name in args.models:
            source = APP_DIR / f"{model_name}_FP32.mlpackage"
            destination = variant_dir / f"{model_name}_{tag}.mlpackage"
            if destination.exists() and not args.overwrite:
                orig_bytes = dir_size_bytes(source)
                comp_bytes = dir_size_bytes(destination)
                info = {
                    "model": model_name,
                    "source": str(source),
                    "destination": str(destination),
                    "precision": "FP16" if (args.fp16 and model_name not in FP16_SKIP) else "FP32",
                    "nbits": nbits,
                    "mode": args.mode,
                    "granularity": args.granularity,
                    "group_size": args.group_size if args.granularity == "per_grouped_channel" else None,
                    "orig_bytes": orig_bytes,
                    "orig_weight_bytes": weight_bin_bytes(source),
                    "palettized_bytes": comp_bytes,
                    "palettized_weight_bytes": weight_bin_bytes(destination),
                    "compression_ratio": round(orig_bytes / max(1, comp_bytes), 3),
                    "skipped_existing": True,
                }
                print(f"[skip] {model_name} ({tag}): {comp_bytes/1e6:.2f} MB ({info['compression_ratio']}x)")
                results.append(info)
                continue

            print(f"[palettize] {model_name} -> {tag} ...", flush=True)
            info = palettize_one(
                source,
                destination,
                nbits=nbits,
                mode=args.mode,
                granularity=args.granularity,
                group_size=args.group_size,
                use_fp16=args.fp16,
                preset=preset,
                workers=args.workers,
            )
            print(
                f"  done in {info['seconds']}s: "
                f"{info['orig_bytes']/1e6:.2f} MB -> {info['palettized_bytes']/1e6:.2f} MB "
                f"({info['compression_ratio']}x)",
                flush=True,
            )
            results.append(info)

        (variant_dir / "sizes.json").write_text(json.dumps(
            [r for r in results if Path(r["destination"]).parent == variant_dir], indent=2
        ) + "\n")


if __name__ == "__main__":
    main()
