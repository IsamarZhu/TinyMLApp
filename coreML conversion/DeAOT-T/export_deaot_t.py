"""Export the DeAOT-T encoder and a fixed-shape propagation step to Core ML."""

import argparse
from pathlib import Path
import sys
from types import MethodType

import coremltools as ct
import numpy as np
from PIL import Image
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
TRACKER = PROJECT / "LightHQ-SMem" / "DMAOT-VOTS2023"
CHECKPOINT = TRACKER / "pretrained_models" / "DeAOTT_PRE_YTB_DAV.pth"
IMAGE = PROJECT / "sam-hq" / "demo" / "input_imgs" / "dog.jpg"
SIZE = 241
FEATURES = ("feature_4x", "feature_8x", "feature_16x", "projected_16x")
MEMORY = ("long_k", "long_v", "long_id_v",
          "short_k", "short_v", "short_id_v")

sys.path.insert(0, str(TRACKER / "dmaot"))
from configs.default import DefaultEngineConfig
from networks.layers.attention import LocalGatedPropagation
from networks.models import build_vos_model


def load_tracker(checkpoint):
    cfg = DefaultEngineConfig(model="deaott")
    model = build_vos_model(cfg.MODEL_VOS, cfg).eval()
    # The official checkpoint includes NumPy scalars in its training metadata.
    numpy_types = [
        (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
    ]
    with torch.serialization.safe_globals(numpy_types):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = data.get("state_dict", data.get("model", data))
    model.load_state_dict({key.removeprefix("module."): value for key, value in weights.items()})
    return model


def image_tensor(image):
    rgb = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    normalized = (rgb / 255.0 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    return torch.from_numpy(normalized.transpose(2, 0, 1)[None].astype(np.float32))


def example_inputs(image_path):
    with Image.open(image_path) as image:
        reference = image_tensor(image)
        current = image_tensor(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    # A box on the sample dog supplies a deterministic first-frame object mask.
    labels = torch.zeros((1, SIZE, SIZE), dtype=torch.long)
    labels[:, 85:181, 92:214] = 1
    return reference, current, labels


class Encoder(nn.Module):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def forward(self, frame):
        return tuple(self.tracker.encode_image(frame))


class Propagation(nn.Module):
    def __init__(self, tracker, position, spatial_shape):
        super().__init__()
        self.tracker = tracker
        self.register_buffer("position", position)
        self.spatial_shape = spatial_shape

    def forward(self, feature_4x, feature_8x, feature_16x, projected_16x,
                long_k, long_v, long_id_v,
                short_k, short_v, short_id_v):
        features = (feature_4x, feature_8x, feature_16x, projected_16x)
        embeddings, _, _, _ = self.tracker.LSTT_forward(
            features, ((long_k, long_v, None, long_id_v),),
            ((short_k, short_v, None, short_id_v),),
            pos_emb=self.position, size_2d=self.spatial_shape,
        )
        return self.tracker.decode_id_logits(embeddings, features)


def make_propagation(tracker, reference, labels):
    features = tracker.encode_image(reference)
    projected = features[-1]
    spatial_shape = tuple(projected.shape[-2:])
    position = tracker.get_pos_emb(projected).flatten(2).permute(2, 0, 1)
    one_hot = nn.functional.one_hot(labels, tracker.max_obj_num + 1)
    identity = tracker.get_id_emb(one_hot.permute(0, 3, 1, 2).float())
    identity = identity.flatten(2).permute(2, 0, 1)
    _, _, long_memory, short_memory = tracker.LSTT_forward(
        features, None, None, identity, pos_emb=position, size_2d=spatial_shape,
    )
    memory = tuple(layer[index] for layer in (long_memory[0], short_memory[0])
                   for index in (0, 1, 3))
    return Propagation(tracker, position, spatial_shape).eval(), memory


def gather_windows(attention, x):
    # A fixed index grid avoids the large dense convolution used to lower unfold.
    padded = nn.functional.pad(x, (attention.max_dis * attention.dilation,) * 4)
    indices = attention.window_indices
    return padded.flatten(2).index_select(2, indices).reshape(
        x.shape[0], x.shape[1] * attention.window_size**2, -1,
    )


def lower_local_attention(propagation):
    height, width = propagation.spatial_shape
    for attention in propagation.modules():
        if isinstance(attention, LocalGatedPropagation):
            pad = attention.max_dis * attention.dilation
            stride = width + 2 * pad
            pixels = torch.arange(height)[:, None] * stride + torch.arange(width)
            offsets = torch.arange(attention.window_size) * attention.dilation
            window = offsets[:, None] * stride + offsets
            indices = (window.flatten()[:, None] + pixels.flatten()).flatten()
            attention.register_buffer("window_indices", indices)
            attention.enable_corr = False
            attention.pad_and_unfold = MethodType(gather_windows, attention)


def export(model, inputs, input_names, output_names, name, output_dir):
    traced = torch.jit.trace(model, inputs)
    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(name=key, shape=value.shape, dtype=np.float32)
                for key, value in zip(input_names, inputs, strict=True)],
        outputs=[ct.TensorType(name=key, dtype=np.float32) for key in output_names],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=True,
    )
    path = output_dir / f"{name}.mlpackage"
    converted.save(str(path))
    print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--image", type=Path, default=IMAGE)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--encoder-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        tracker = load_tracker(args.checkpoint)
        reference, current, labels = example_inputs(args.image)
        encoder = Encoder(tracker).eval()
        export(encoder, (current,), ("frame",), FEATURES,
               "DeAOTTEncoder_FP32", args.output_dir)
        if not args.encoder_only:
            propagation, memory = make_propagation(tracker, reference, labels)
            inputs = (*encoder(current), *memory)
            expected = propagation(*inputs)
            lower_local_attention(propagation)
            torch.testing.assert_close(propagation(*inputs), expected)
            export(propagation, inputs, FEATURES + MEMORY,
                   ("mask_logits",), "DeAOTTPropagation_FP32", args.output_dir)


if __name__ == "__main__":
    main()
