import numpy as np
import torch
from torch import nn
import coremltools as ct

from segment_anything import sam_model_registry

# this script defines two wrappers with fixed tensor input and output signatures
# image encoder accepts a 1024×1024 RGB image, and the decoder accepts a box prompt in that image's coordinate system
# -> LightHQEncoder_FP32.mlpackage
# Image encoder and intermediate features
# -> LightHQDecoder_FP32.mlpackage
# Box prompt and HQ mask decoder


CHECKPOINT = "pretrained_checkpoint/sam_hq_vit_tiny.pth"
PRECISION = ct.precision.FLOAT16
SUFFIX = "FP16"

sam = sam_model_registry["vit_tiny"](checkpoint=CHECKPOINT).cpu().eval()


# 1. Image encoder
class ImageEncoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.encoder = sam.image_encoder

        self.register_buffer("mean", sam.pixel_mean[None].clone())
        self.register_buffer("std", sam.pixel_std[None].clone())

    def forward(self, image):
        # Input: RGB pixels in [0, 255], shape [1,3,1024,1024]
        image = (image - self.mean) / self.std

        embedding, intermediate = self.encoder(image)

        return embedding, intermediate[0]


# 2. Bounding-box prompt + mask decoder
class BoxMaskDecoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.prompt = sam.prompt_encoder
        self.decoder = sam.mask_decoder

        # Precompute fixed positional and no-mask embeddings.
        self.register_buffer(
            "image_pe", self.prompt.get_dense_pe().detach().clone()
        )
        self.register_buffer(
            "no_mask",
            self.prompt.no_mask_embed.weight.detach()
            .reshape(1, 256, 1, 1)
            .expand(1, 256, 64, 64)
            .clone(),
        )

    def forward(self, image_embedding, intermediate, box):
        # One box in [x0,y0,x1,y1] format.
        sparse = self.prompt._embed_boxes(box)

        mask_logits, quality = self.decoder(
            image_embeddings=image_embedding,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=self.no_mask,
            multimask_output=False,
            hq_token_only=False,
            interm_embeddings=[intermediate],
        )

        return mask_logits, quality


encoder = ImageEncoder(sam).eval()
decoder = BoxMaskDecoder(sam).eval()

example_image = torch.rand(1, 3, 1024, 1024) * 255
example_box = torch.tensor([[200.0, 200.0, 800.0, 800.0]])

with torch.inference_mode():
    embedding, intermediate = encoder(example_image)

    # Capture the PyTorch computation graphs.
    traced_encoder = torch.jit.trace(encoder, example_image)
    traced_decoder = torch.jit.trace(
        decoder, (embedding, intermediate, example_box)
    )

print("Embedding:", embedding.shape)
print("Intermediate:", intermediate.shape)

# Convert image encoder.
ml_encoder = ct.convert(
    traced_encoder,
    convert_to="mlprogram",
    inputs=[
        ct.ImageType(
            name="image",
            shape=(1, 3, 1024, 1024),
            color_layout=ct.colorlayout.RGB,
            scale=1.0,
        )
    ],
    outputs=[
        ct.TensorType(name="image_embedding"),
        ct.TensorType(name="intermediate"),
    ],
    minimum_deployment_target=ct.target.iOS17,
    compute_precision=PRECISION,
)

ml_encoder.save(f"LightHQEncoder_{SUFFIX}.mlpackage")
print("Saved image encoder")

# Convert prompt encoder + mask decoder.
ml_decoder = ct.convert(
    traced_decoder,
    convert_to="mlprogram",
    inputs=[
        ct.TensorType(
            name="image_embedding",
            shape=(1, 256, 64, 64),
            dtype=np.float32,
        ),
        ct.TensorType(
            name="intermediate",
            shape=(1, 64, 64, 160),
            dtype=np.float32,
        ),
        ct.TensorType(
            name="box",
            shape=(1, 4),
            dtype=np.float32,
        ),
    ],
    outputs=[
        ct.TensorType(name="mask_logits"),
        ct.TensorType(name="quality"),
    ],
    minimum_deployment_target=ct.target.iOS17,
    compute_precision=PRECISION,
)

ml_decoder.save(f"LightHQDecoder_{SUFFIX}.mlpackage")
print("Saved mask decoder")
