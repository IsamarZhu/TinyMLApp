# DeAOT-T Core ML conversion

This experiment uses the standard `deaott` configuration in the sibling
LightHQ-SMem checkout at commit `710a973`. It uses the pretrained
`DeAOTT_PRE_YTB_DAV.pth` checkpoint listed in the integration repo's manifest
(SHA-256 `40f275ead95ccda9efd3dc0df0e047ca6344cee301f905ed6f3aa05a7dfb2706`).

Run from this folder on an Apple Silicon Mac with Python 3.11. NumPy 1.26 is
pinned because the propagation conversion hits a scalar conversion error with
NumPy 2.4.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 coremltools==9.0 numpy==1.26.4 pillow
python export_deaot_t.py
python test_coreml.py
```

Both scripts accept `--checkpoint`, `--image`, and `--encoder-only`.
The default image is the dog photo from the neighboring sam-hq checkout.
The test seeds reference memory in PyTorch with a rectangular foreground mask
and tracks into a horizontally flipped copy of the image.

- `DeAOTTEncoder_FP32.mlpackage` takes a normalized RGB float32 tensor of
  shape `[1, 3, 241, 241]` and returns four feature tensors. Preprocessing
  resizes the frame and applies the tracker’s RGB mean and standard deviation.
- `DeAOTTPropagation_FP32.mlpackage` takes those four features plus six
  explicit memory tensors, with one reference frame in each memory bank.
  It returns raw identity logits. The test gives both runtimes the same
  reference memory and compares all feature tensors, logits, and foreground
  mask IoU on the Mac CPU.

The fixed-shape packages target iOS 16 or later. Reference-mask initialization
and memory updates still run outside Core ML. This checks one tracking step
independently of Light HQ-SAM and DINO. Device performance and multi-frame
tracking remain to be measured.
