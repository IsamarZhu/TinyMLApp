#!/usr/bin/env python3
"""Make FP16 copies of the app's FP32 tracking models, so they can run on the Neural Engine.

    python convert_fp16.py                      # converts every TinyMLApp/*_FP32.mlpackage
    python convert_fp16.py --check              # also compares FP16 vs FP32 outputs on this Mac

No PyTorch or checkpoints are needed: each FP32 ML program is loaded back into MIL and
re-converted with compute_precision=FLOAT16. Inputs and outputs stay float32 (Core ML adds
casts), so the Swift code feeds both variants the same way. The original input and output
descriptions, including the tracker step's 943...9430 memory range, are copied over.

Needs coremltools 9.0.
"""

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil.frontend.milproto.load import load as load_milproto

APP = Path(__file__).resolve().parents[1] / "TinyMLApp"
TARGETS = {7: ct.target.iOS16, 8: ct.target.iOS17, 9: ct.target.iOS18}
# Not converted. On demo frames the EfficientViT-SAM-L0 image encoder loses accuracy in FP16
# throughout the network (every quarter of it, converted alone, drops embedding cosine to
# ~0.97), and its box masks fall to 0.1-0.3 IoU against FP32. Keeping the attention matmuls
# and divisions in FP32 did not help. The app runs this encoder in FP32 in FP16 mode.
SKIP = {"EfficientViTSamL0Encoder"}


def convert(source: Path, destination: Path, keep_fp32=frozenset()) -> None:
    fp32 = ct.models.MLModel(str(source), skip_model_load=True)
    spec = fp32.get_spec()
    program = load_milproto(spec, spec.specificationVersion, fp32.weights_dir)
    precision = (ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type not in keep_fp32)
                 if keep_fp32 else ct.precision.FLOAT16)
    fp16 = ct.convert(program, convert_to="mlprogram", compute_precision=precision,
                      minimum_deployment_target=TARGETS.get(spec.specificationVersion, ct.target.iOS17),
                      skip_model_load=True)
    converted = fp16.get_spec()
    # Keep the exact feature descriptions (names, float32 types, flexible shape ranges).
    converted.description.CopyFrom(spec.description)
    converted.description.metadata.userDefined["precision"] = "FP16"
    ct.models.MLModel(converted, weights_dir=fp16.weights_dir, skip_model_load=True).save(str(destination))


def random_inputs(model: ct.models.MLModel, rng: np.random.Generator) -> dict:
    inputs = {}
    for feature in model.get_spec().description.input:
        shape = list(feature.type.multiArrayType.shape)
        name = feature.name
        if name == "one_hot":  # a valid label map: background everywhere, one object block
            x = np.zeros(shape, np.float32)
            x[:, 0] = 1
            x[:, 0, : shape[2] // 2, : shape[3] // 2] = 0
            x[:, 1, : shape[2] // 2, : shape[3] // 2] = 1
        elif name == "boxes":
            x = np.tile(np.array([[40, 40, 300, 260]], np.float32), (shape[0], 1))
        else:
            x = rng.standard_normal(shape).astype(np.float32)
        inputs[name] = x
    return inputs


def check(source: Path, destination: Path) -> None:
    rng = np.random.default_rng(0)
    fp32 = ct.models.MLModel(str(source), compute_units=ct.ComputeUnit.CPU_ONLY)
    fp16 = ct.models.MLModel(str(destination), compute_units=ct.ComputeUnit.CPU_ONLY)
    inputs = random_inputs(fp32, rng)
    # The decoder needs a real embedding; feed it random features of the right scale.
    a, b = fp32.predict(inputs), fp16.predict(inputs)
    for name in a:
        x, y = np.asarray(a[name], np.float32), np.asarray(b[name], np.float32)
        scale = float(np.abs(x).max()) or 1.0
        error = float(np.abs(x - y).max())
        finite = bool(np.isfinite(y).all())
        print(f"  {name:16s} max|fp32| {scale:10.3g}  max|diff| {error:10.3g}  "
              f"relative {error / scale:8.2e}  finite {finite}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare FP16 and FP32 outputs on this Mac")
    parser.add_argument("--only", help="convert a single model, e.g. DeAOTTVideoStep")
    parser.add_argument("--keep-fp32", help="comma-separated op types to keep in FP32 (overrides KEEP_FP32)")
    args = parser.parse_args()
    sources = sorted(APP.glob("*_FP32.mlpackage"))
    if args.only:
        sources = [s for s in sources if s.name.startswith(args.only + "_")]
    for source in sources:
        destination = source.with_name(source.name.replace("_FP32", "_FP16"))
        print(f"{source.name} -> {destination.name}")
        model = source.name[:-len("_FP32.mlpackage")]
        if model in SKIP and not args.only:
            print(f"skipping {source.name} (stays FP32, see SKIP)")
            continue
        keep = set(args.keep_fp32.split(",")) if args.keep_fp32 else set()
        if keep:
            print(f"  keeping in FP32: {sorted(keep)}")
        convert(source, destination, frozenset(keep))
        if args.check:
            check(source, destination)


if __name__ == "__main__":
    main()
