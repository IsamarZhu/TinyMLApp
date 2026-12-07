#!/usr/bin/env python3
"""Build the TinyMLApp DAVIS fixture from official DAVIS 2017 images and masks."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from download_davis_blackswan import download_file

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/deaott__efficientvit_sam_l0.json"
TRACKER_INPUTS = ("image", "long_k", "long_v", "long_id_v", "short_k", "short_v", "short_id_v")
DINO_URL = "https://huggingface.co/facebook/dinov2-small/resolve/main/"
TRACKER_URL = "https://drive.google.com/uc?id=1ThWIZQS03cYWx1EKNN8MIMnJS5eRowzr"
# Official sources and SHA-256 values from the LightHQ-SMem WEIGHTS.md.
CHECKPOINTS = {
    "trackers/DeAOTT_PRE_YTB_DAV.pth": (
        TRACKER_URL, "40f275ead95ccda9efd3dc0df0e047ca6344cee301f905ed6f3aa05a7dfb2706"),
    "refiners/efficientvit_sam_l0.pt": (
        "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt",
        "c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8"),
    "dino/dinov2-small/config.json": (
        DINO_URL + "config.json", "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"),
    "dino/dinov2-small/model.safetensors": (
        DINO_URL + "model.safetensors", "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
    "dino/dinov2-small/preprocessor_config.json": (
        DINO_URL + "preprocessor_config.json", "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"),
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")


def ensure_checkpoints(weights):
    for relative, (url, digest) in CHECKPOINTS.items():
        path = weights / relative
        if path.is_file():
            verify(path, digest)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            print(f"Downloading {relative}", flush=True)
            if url == TRACKER_URL:
                import gdown

                if not gdown.download(url, str(staged)):
                    raise OSError(f"Download failed for {relative}. Save the file from {url} to {path}.")
            else:
                download_file(url, staged)
            verify(staged, digest)
            staged.rename(path)


def prepare_benchmark(repo, weights, davis, sequence, output):
    import coremltools as ct
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(repo))
    from hqsmem.api import build_pipeline
    from hqsmem.export_probe import _tracker_examples
    from hqsmem.selection import tight_bounding_box

    image_folder = davis / "JPEGImages/480p" / sequence
    mask_folder = davis / "Annotations/480p" / sequence
    frames = sorted(path.stem for path in image_folder.glob("*.jpg"))
    if sequence not in (davis / "ImageSets/2017/val.txt").read_text().split() or not 2 <= len(frames) <= 330:
        raise ValueError("Choose a DAVIS 2017 validation sequence with 2–330 frames.")

    def read_image(name):
        path = image_folder / f"{name}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def read_mask(name):
        with Image.open(mask_folder / f"{name}.png") as image:
            return np.array(image, dtype=np.uint8)

    first = read_image(frames[0])
    labels = read_mask(frames[0])
    ids = np.unique(labels).tolist()
    if ids not in ([0, 1], [0, 1, 2], [0, 1, 2, 3]) or labels.shape != first.shape[:2]:
        raise ValueError("The seed must match the image and contain background and 1–3 consecutive object IDs.")

    def export(name, network, tensors, inputs, outputs, shapes=None):
        traced = torch.jit.trace(network.eval(), tensors, check_trace=False)
        shapes = shapes if shapes is not None else [tuple(t.shape) for t in tensors]
        model = ct.convert(
            traced,
            inputs=[ct.TensorType(name=n, shape=s, dtype=np.float32) for n, s in zip(inputs, shapes, strict=True)],
            outputs=[ct.TensorType(name=n, dtype=np.float32) for n in outputs],
            convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.iOS17, skip_model_load=True,
        )
        model.save(str(output / f"{name}_FP32.mlpackage"))

    def write(name, tensor):
        tensor.detach().contiguous().numpy().astype("<f4", copy=False).tofile(output / name)

    ensure_checkpoints(weights)
    torch.set_num_threads(4)
    pipe = build_pipeline(repo / CONFIG, weights, "cpu")
    pipe.start(first, labels)
    engine = pipe.tracker.sub_engines[0]
    height, width = labels.shape
    th, tw = engine.input_size_2d
    gh, gw = engine.enc_size_2d
    dh, dw = pipe.appearance.grid_for(height, width)
    output.mkdir()

    with torch.no_grad():
        tracker = pipe.tracker.networks()
        step, _ = _tracker_examples(pipe.tracker, first, labels, 1)
        grid = step[1].shape[0]
        memory = ct.RangeDim(grid, grid * pipe.config.memory.capacity, default=grid, symbol="memory_tokens")
        shapes = [tuple(x.shape) for x in step]
        for index in (1, 2, 3):
            shapes[index] = (memory, *shapes[index][1:])
        export("DeAOTTVideoStep", tracker["step"], step, TRACKER_INPUTS,
               ("mask_logits", "current_k", "current_v"), shapes)
        export("DeAOTTMemoryWrite", tracker["memory_write"], (torch.zeros((1, 11, th, tw)),),
               ("one_hot",), ("id_v",))
        dino = pipe.appearance.preprocess(first).clone()
        export("DinoV2Small", pipe.appearance.net, (dino,), ("image",), ("patch_tokens",))

        refiner = pipe.refiner
        image, (rh, rw) = refiner.preprocess(first)
        embedding = refiner.encoder_net(image)
        boxes = [tight_bounding_box(labels == obj) for obj in ids[1:]]
        boxes += [boxes[-1]] * (3 - len(boxes))
        prompts = torch.from_numpy(refiner.transform.apply_boxes(np.asarray(boxes, dtype=np.float32), (height, width)))
        export("EfficientViTSamL0Encoder", refiner.encoder_net, (image,), ("image",), ("image_embedding",))
        export("EfficientViTSamL0Decoder", refiner.decoder_net, (embedding, prompts),
               ("image_embedding", "boxes"), ("mask_logits", "iou_scores"))

        for obj in ids:
            key, value, _, identity = engine.object_memories[obj][0][0]
            for name, tensor in zip(("k", "v", "id"), (key, value, identity), strict=True):
                write(f"seed_{obj}_{name}.bin", tensor)
        for name, tensor in zip(("k", "v", "id"), pipe.tracker.memory_tensors()[3:], strict=True):
            write(f"short_{name}.bin", tensor)
        labels.tofile(output / "labels.bin")

        with (output / "GroundTruth.bin").open("wb") as ground_truth:
            for index, name in enumerate(frames):
                frame = first if index == 0 else read_image(name)
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Unexpected image size for {name}: {frame.shape}")
                if index:
                    annotation = read_mask(name)
                    if annotation.shape != labels.shape or not np.isin(annotation, ids).all():
                        raise ValueError(f"Unexpected annotation dimensions or object IDs for {name}.")
                    ground_truth.write(annotation.tobytes())
                    write(f"tracker_{index}.bin", pipe.tracker.preprocess(frame))
                    write(f"refiner_{index}.bin", refiner.preprocess(frame)[0])
                write(f"dino_{index}.bin", pipe.appearance.preprocess(frame))

    manifest = dict(dataset="davis", clip=sequence, frameCount=len(frames), objectCount=len(ids) - 1,
                    width=width, height=height, trackerHeight=th, trackerWidth=tw,
                    gridHeight=gh, gridWidth=gw, dinoRows=dh, dinoCols=dw,
                    refinerHeight=rh, refinerWidth=rw, sourceFrames=frames)
    (output / "benchmark.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--hqsmem-repo", type=Path, default=ROOT.parent / "LightHQ-SMem")
    parser.add_argument("--weights", type=Path, default=ROOT / ".benchmark-data/weights")
    parser.add_argument("--sequence", default="blackswan")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    repo = args.hqsmem_repo.resolve()
    output = args.output.resolve()
    if not (repo / CONFIG).is_file():
        parser.error(f"LightHQ-SMem sources not found in {repo}. Follow the clone instructions in README.md.")
    if not (args.davis_root / "ImageSets/2017/val.txt").is_file():
        parser.error(f"DAVIS data is missing in {args.davis_root}. Run scripts/download_davis_blackswan.py first.")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        fixture = Path(temporary) / output.name
        prepare_benchmark(repo, args.weights, args.davis_root, args.sequence, fixture)
        fixture.rename(output)
    print(f"Import this folder in TinyMLApp: {output}")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError) as error:
        sys.exit(f"DAVIS benchmark preparation failed: {error}")
