"""Compare Core ML CPU predictions against PyTorch using shared reference memory."""

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from export_deaot_t import (
    CHECKPOINT, FEATURES, HERE, IMAGE, MEMORY, example_inputs, load_tracker,
    make_propagation,
)


def report(name, expected, actual):
    if actual.shape != expected.shape:
        raise AssertionError(f"{name}: shape {actual.shape}, expected {expected.shape}")
    error = np.abs(expected - actual)
    print(f"{name:16} {actual.shape}  MAE={error.mean():.6g}  max={error.max():.6g}")
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=2e-3, err_msg=name)


def load_package(directory, name):
    return ct.models.MLModel(str(directory / f"{name}.mlpackage"),
                             compute_units=ct.ComputeUnit.CPU_ONLY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--image", type=Path, default=IMAGE)
    parser.add_argument("--model-dir", type=Path, default=HERE)
    parser.add_argument("--encoder-only", action="store_true")
    args = parser.parse_args()

    tracker = load_tracker(args.checkpoint)
    reference, current, labels = example_inputs(args.image)
    encoder = load_package(args.model_dir, "DeAOTTEncoder_FP32")
    with torch.no_grad():
        expected_features = tracker.encode_image(current)
        actual_features = encoder.predict({"frame": current.numpy()})
        for name, expected in zip(FEATURES, expected_features, strict=True):
            report(name, expected.numpy(), actual_features[name])
        if args.encoder_only:
            return

        propagation, memory = make_propagation(tracker, reference, labels)
        expected = propagation(*expected_features, *memory).numpy()

    inputs = {name: actual_features[name] for name in FEATURES}
    inputs.update({name: tensor.numpy() for name, tensor in zip(MEMORY, memory, strict=True)})
    step = load_package(args.model_dir, "DeAOTTPropagation_FP32")
    actual = step.predict(inputs)["mask_logits"]
    report("mask_logits", expected, actual)

    # Suppress unused identities, as the tracker does for a one-object sequence.
    expected_mask = expected[0, :2].argmax(axis=0) == 1
    actual_mask = actual[0, :2].argmax(axis=0) == 1
    union = np.count_nonzero(expected_mask | actual_mask)
    if union == 0:
        raise AssertionError("Empty foreground in both predictions. Mask parity is inconclusive.")
    iou = np.count_nonzero(expected_mask & actual_mask) / union
    print(f"Foreground IoU: {iou:.6f} ({union} foreground pixels in union)")
    if iou < 0.99:
        raise AssertionError(f"Expected foreground IoU >= 0.99, got {iou:.6f}")


if __name__ == "__main__":
    main()
