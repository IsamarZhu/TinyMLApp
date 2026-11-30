# test that the coreML version of light hq-sam produces same segmentation results as the pytorch version


import numpy as np
import torch
import coremltools as ct
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

# Use a square image for this first test.
image = (
    Image.open("demo/input_imgs/dog.jpg").convert("RGB").resize((1024, 1024))
)

rgb = np.asarray(image)
box = np.array([390, 380, 910, 770], dtype=np.float32)

# Original PyTorch model.
sam = (
    sam_model_registry["vit_tiny"](
        checkpoint="pretrained_checkpoint/sam_hq_vit_tiny.pth"
    )
    .cpu()
    .eval()
)

predictor = SamPredictor(sam)

with torch.inference_mode():
    predictor.set_image(rgb)

    _, _, reference_low_res = predictor.predict(
        box=box,
        multimask_output=False,
        hq_token_only=False,
        return_logits=True,
    )

# Core ML models.
encoder = ct.models.MLModel(
    "LightHQEncoder_FP32.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY,
)

decoder = ct.models.MLModel(
    "LightHQDecoder_FP32.mlpackage",
    compute_units=ct.ComputeUnit.CPU_ONLY,
)

encoded = encoder.predict({"image": image})

decoded = decoder.predict(
    {
        "image_embedding": encoded["image_embedding"],
        "intermediate": encoded["intermediate"],
        "box": box.reshape(1, 4),
    }
)

# Compare 256x256 mask logits.
reference = reference_low_res[0]
actual = decoded["mask_logits"][0, 0]

mae = np.mean(np.abs(reference - actual))
max_error = np.max(np.abs(reference - actual))

ref_mask = reference > 0
ml_mask = actual > 0

intersection = np.logical_and(ref_mask, ml_mask).sum()
union = np.logical_or(ref_mask, ml_mask).sum()
iou = intersection / union if union else 1.0

print("Mean absolute error:", mae)
print("Max absolute error:", max_error)
print("Binary mask IoU:", iou)

# Upsample logits BEFORE thresholding.
upscaled = torch.nn.functional.interpolate(
    torch.from_numpy(actual).reshape(1, 1, 256, 256),
    size=(1024, 1024),
    mode="bilinear",
    align_corners=False,
)[0, 0].numpy()

mask = upscaled > 0

overlay = np.zeros((1024, 1024, 4), dtype=np.uint8)
overlay[mask] = [0, 255, 0, 110]

result = Image.alpha_composite(
    image.convert("RGBA"),
    Image.fromarray(overlay, mode="RGBA"),
)
result.save("coreml_overlay.png")

print("Saved coreml_overlay.png")
