# iPhone tracking benchmark results

The iPhone 17 Pro Max measured **49% lower median frame latency on the
bundled demo** and **63% lower on DAVIS** in the FP32 CPU + GPU runs without
prewarming. These comparisons use Release builds, DeAOT-T + EfficientViT-SAM L0
with DINOv2-S, and refinement on every frame. The reports record iOS 18.6.2
for the iPhone 13 Pro and iOS 27.2.1 for the iPhone 17 Pro Max. The results
reflect each device and its software configuration.

## Bundled demo

The clip is `1001_3iEIq5HBY1s` at 640 × 360 with three tracked objects and 44
timed frames after the tracker seed. IoU measures agreement with the PyTorch
reference masks.

| iPhone | Precision | Core ML compute units | Prewarm passes | Median (ms/frame) | Frame 1 (ms) | Frame 31 (ms) | Mean IoU | Min. object-frame IoU | Report |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 13 Pro | FP32 | CPU + GPU | Off | 304.7 | 867.8 | 345.0 | 0.9998845 | 0.9862 | [JSON](iphone13pro/demo-2026-12-06_14-49-28.json) |
| 17 Pro Max | FP32 | CPU + GPU | 0 | 155.0 | 902.4 | 317.2 | 0.9996300 | 0.9815 | [JSON](iphone17promax/fp32_cpu_gpu_no_prewarm.json) |
| 17 Pro Max | FP32 | CPU + GPU | 2 | 153.7 | 153.5 | 158.2 | 0.9996300 | 0.9815 | [JSON](iphone17promax/fp32%2Bcpu%2Bgpu%2Bpre-warm.json) |
| 17 Pro Max | FP16, SAM encoder FP32 | CPU + Neural Engine | 2 | 400.9 | 401.3 | 399.8 | 0.9905151 | 0.6766 | [JSON](iphone17promax/fp16_cpu_neural_engine.json) |
| 17 Pro Max | FP16, SAM encoder FP32 | All compute units | 2 | 108.0 | 121.7 | 104.9 | 0.9897558 | 0.6766 | [JSON](iphone17promax/fp16_all_compute.json) |

The iPhone 13 Pro demo report predates the `prewarmPasses` field. It came
from the app version before the prewarm control was added.

On the 17 Pro Max, prewarming reduced the first-frame and frame-31 spikes
while leaving the FP32 median near 155 ms. The app prewarms DeAOT with one
and two long-term memory entries. Frame 31 is the first step after the
memory grows. Prewarm predictions are timed separately under
`initialization.prewarmMs` and run before the timed replay.

The mixed-precision run with all compute units had the lowest demo median
and showed lower mask agreement, especially on the worst object-frame pair.
The gap between that run and the CPU + Neural Engine run compares two
requested compute settings. The exports do not identify the hardware Core ML
used for individual operations.

### Why the FP32 IoU differs between phones

Both phones were scored against the same saved FP32 PyTorch masks. Nearly the
entire mean IoU gap comes from object 2 on frames 4 and 6. The iPhone 13 Pro
matched the reference exactly on both frames. The iPhone 17 Pro Max label
maps had 35 and 44 differing pixels on those frames, respectively. Prewarming
left the iPhone 17 Pro Max's IoU unchanged.

Small numerical differences can flip pixel labels or change which candidate
mask wins when scores are close. A few dozen pixels can move the IoU of a
small object because IoU divides the overlapping area by the union of the
two masks. The exported overlap counts show where the masks differ. They
cannot identify which model stage caused the difference.

The demo measures agreement with PyTorch. On DAVIS, both phones scored
0.9578 mean region IoU against the dataset's ground-truth masks in the
matched FP32 runs.

## DAVIS replay

The `blackswan` fixture runs at 854 × 480 with one tracked object and 49 timed
frames after the tracker seed. IoU measures region overlap with the DAVIS
ground-truth masks.

| iPhone | Precision | Core ML compute units | Refinement | Prewarm passes | Median (ms/frame) | Frame 1 (ms) | Mean region IoU | Report |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 13 Pro | FP32 | CPU + GPU | Every frame | 0 | 473.6 | 17818.2 | 0.9578004 | [JSON](iphone13pro/davis-2026-12-07_14-46-06.json) |
| 13 Pro | FP32 | CPU + GPU | Every frame | 2 | 470.0 | 489.5 | 0.9578004 | [JSON](iphone13pro/davis-2026-12-07_14-50-13.json) |
| 17 Pro Max | FP32 | CPU + GPU | Every frame | 0 | 174.0 | 2043.3 | 0.9577917 | [JSON](iphone17promax/davis_cpu_gpu_no_prewarm.json) |
| 17 Pro Max | FP32 | CPU + GPU | Every frame | 2 | 174.4 | 173.7 | 0.9577917 | [JSON](iphone17promax/davis_cpu_gpu_prewarm.json) |
| 17 Pro Max | FP16, SAM encoder FP32 | All compute units | Every 3 frames | 2 | 45.3 | 195.1 | 0.9607807 | [JSON](iphone17promax/davis_fp16_all_prewarm_every3frames.json) |

In the every-frame FP32 runs, both devices had nearly identical region IoU.
The 45.3 ms result combines a different precision, compute-unit setting, and
refinement schedule. DeAOT continues tracking each frame in that run, with
DINO and EfficientViT-SAM scheduled every third frame. Its median includes
both refinement and tracker-only frames.

See the [app README](../README.md#run-lvos-or-davis-on-iphone) for fixture
preparation and iPhone export instructions.
