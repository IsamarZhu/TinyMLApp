# TinyMLApp
ios app for MIT tinyML

## Download models and demo data

Assets are hosted in [Google Drive](https://drive.google.com/drive/folders/1JqZqbGoHSdqYBr9YJq6Cm5mky52Pndys?usp=sharing).
The manifest already contains the individual archive links.

Install Python 3, then run from the repository root:

```sh
python3 -m venv .venv-assets
.venv-assets/bin/python -m pip install gdown
.venv-assets/bin/python scripts/assets.py download
```

### What the asset script does

[`scripts/assets.py`](scripts/assets.py) sets up the files Xcode bundles with the app.

- `download` installs the complete Core ML model packages and the preprocessed inputs
  for the bundled 45-frame tracking demo. It reads the Drive URLs and expected
  paths from [`assets-manifest.json`](assets-manifest.json), reuses verified ZIPs
  in `.asset-cache/`, and checks each archive's SHA-256 before extracting it.
- `download --demo-only` installs the replay inputs if the demo folder is missing.
  If the inputs are already present, it repairs missing PyTorch comparison files
  from [`scripts/demo-references.zip`](scripts/demo-references.zip). Those files
  let the app report mask IoU against PyTorch for both refinement schedules.
- `pack` creates the Drive ZIPs from local assets and updates the manifest with
  their checksums, sizes, and install paths. The maintainer uploads the ZIPs to
  Drive separately.

Add `--include-conversion` to also download the models used by the conversion scripts:

```sh
.venv-assets/bin/python scripts/assets.py download --include-conversion
```

If the model folders already exist, use `--demo-only` to repair just the replay.
Use `--force` when you want the script to replace existing asset folders.
You can also extract the Drive ZIPs at the repository root, then run the demo
repair command below before building in Xcode.

### Repair the bundled video demo

If **Run demo** reports a missing `DemoReferenceMetadata.json`, update your
checkout and run this from the repository root on your Mac:

```sh
.venv-assets/bin/python scripts/assets.py download --demo-only
```

The original `tracking-demo.zip` contains the 45-frame replay inputs. This command
adds the PyTorch metadata and mask references for both refinement schedules
from `scripts/demo-references.zip`. It keeps existing frame tensors and model
packages. If you already extracted the Drive ZIP by hand, you can run the same
command with `python3` and skip installing `gdown`. Rebuild in Xcode and reinstall
the app to bundle the new files on your phone.

**Live camera tracking** and the **Light HQ-SAM benchmark** use their own inputs,
so they can run before the bundled video demo is ready.

### Tracking and photo tools

The **Tracking** tab opens the live camera and the benchmark tools. Use
**Run demo** for the bundled clip and **Import DAVIS benchmark** to choose a
prepared DAVIS folder from Files. Open **Tracking settings** to change compute
units, refinement cadence, or prewarming before opening the camera or starting
a benchmark. The **Photo** tab provides Light HQ-SAM segmentation and its
standalone benchmark.

### Run DAVIS on iPhone

Choose the prepared `DAVIS-blackswan-benchmark` folder containing
`benchmark.json`. It contains preprocessed tensors, matching Core ML packages,
and ground-truth masks.

For DAVIS, get the prepared `DAVIS-blackswan-benchmark.zip` from the project
maintainer if it is available. In Files, tap the ZIP to extract it, then import the
extracted `DAVIS-blackswan-benchmark` folder. The optional benchmark stays outside
the Xcode project and the normal asset install.

#### Build the DAVIS fixture from a clean checkout

Run every command below on a Mac from the **TinyMLApp repo root**. Use
Python 3.11, Xcode, and a few gigabytes of free disk space for the Python
environment, downloads, and generated files. The pinned LightHQ-SMem checkout
supplies the PyTorch pipeline. The fixture uses the 50-frame, 854 × 480
`blackswan` sequence from the DAVIS 2017 validation split.

```text
parent-folder/
├── TinyMLApp/     ← run all commands here
└── LightHQ-SMem/ ← model code used during preparation
```

The `../LightHQ-SMem` destination puts the checkout alongside TinyMLApp,
outside the app repo. If that sibling checkout already exists, skip the
`git clone` line and use the pinned revision below.

```sh
git clone https://github.com/eunicechoi04/LightHQ-SMem.git ../LightHQ-SMem
git -C ../LightHQ-SMem checkout --detach b616a2e6400963cda17c8bc1d5d090cc9a24e899
python3.11 -m venv .venv-davis
.venv-davis/bin/python -m pip install -r scripts/requirements-davis.txt
.venv-davis/bin/python scripts/download_davis_blackswan.py .benchmark-data/DAVIS-blackswan &&
.venv-davis/bin/python scripts/prepare_davis_benchmark.py \
  --davis-root .benchmark-data/DAVIS-blackswan \
  .benchmark-data/DAVIS-blackswan-benchmark
```

If your LightHQ-SMem checkout is elsewhere, use that checkout at the pinned
revision and skip the two Git commands above. Run the environment setup and
DAVIS download commands from TinyMLApp, then use this preparation command:

```sh
.venv-davis/bin/python scripts/prepare_davis_benchmark.py \
  --hqsmem-repo "/path/to/LightHQ-SMem" \
  --davis-root .benchmark-data/DAVIS-blackswan \
  .benchmark-data/DAVIS-blackswan-benchmark
```

The first script downloads the [official DAVIS 2017 TrainVal 480p archive](https://davischallenge.org/davis2017/code.html)
(about 794 MiB) using macOS curl with certificate verification. It keeps the 50
`blackswan` images, their masks, and the validation split. To use an official ZIP
you already downloaded, run:

```sh
.venv-davis/bin/python scripts/download_davis_blackswan.py \
  --archive "/path/to/DAVIS-2017-trainval-480p.zip" \
  .benchmark-data/DAVIS-blackswan
```

The preparation script downloads missing DeAOT-T, EfficientViT-SAM L0, and
DINOv2-S checkpoints into `.benchmark-data/weights/` and verifies them against
their SHA-256 checksums. Use `--weights /path/to/weights` to reuse another
checkpoint directory. It writes the five FP32 Core ML packages, preprocessed
tensors, tracker seed, ground-truth masks, and `benchmark.json` to
`.benchmark-data/DAVIS-blackswan-benchmark`. The finished folder is about
787 MiB. Both `.benchmark-data/` and `.venv-davis/` are Git-ignored.

#### Resume after a setup error

- `CERTIFICATE_VERIFY_FAILED` during the DAVIS download usually means you
  ran the older Python downloader. Use the current script, which uses curl
  and the macOS trust store. You can also download the archive in your browser
  and use the `--archive` command above.
- A missing `ImageSets/2017/val.txt` means the source download or extraction
  did not finish, or `--davis-root` points to the wrong folder. Once the
  downloader reports that it extracted 50 frames and masks, rerun only the
  preparation command. It reuses verified checkpoints from earlier attempts.
- If a command reports `Output already exists`, reuse the completed folder
  or give the command a new output path. If the app cannot find
  `benchmark.json`, select the generated benchmark folder in Files.
  The raw `DAVIS-blackswan` folder is input to the Mac preparation script.

#### Run and export the iPhone benchmark

1. Install the app's regular assets using [Download models and demo data](#download-models-and-demo-data).
   Open `TinyMLApp.xcodeproj` in Xcode, use the `TinyMLApp` scheme, and set
   the Run build configuration to **Release** for timing comparisons. Follow
   [the app setup steps](#set-up-app) for signing and Developer Mode, then run
   on the iPhone.
2. Copy the whole `.benchmark-data/DAVIS-blackswan-benchmark` folder to iCloud
   Drive or another location in Files. If transferring a ZIP, keep the top-level
   folder in it and extract it in Files.
3. In **Tracking**, open **Tracking settings** to choose compute units and
   refinement cadence, then tap **Import DAVIS benchmark**. For a baseline run, use
   **CPU only**, **Every frame**, and leave **Pre-warm models (test)** off.
   Select the folder that contains `benchmark.json`.
4. After the run, tap **Export results JSON** and save the
   `davis-YYYY-MM-DD_HH-mm-ss.json` report. A complete `blackswan` run reports
   `timedFrames: 49` and `accuracy.evaluatedFrames: 49`. Frame zero seeds
   the tracker and is excluded from both counts.

The fixture stores the image tensors produced by the LightHQ-SMem PyTorch
preprocessors for DeAOT-T, DINOv2-S, and EfficientViT-SAM L0. The iPhone feeds
those tensors to the corresponding Core ML models and starts from the
first-frame tracker memory computed by PyTorch. From frame 1 onward, Swift
updates tracker memory and builds refiner box prompts from the iPhone's own
predictions. The image tensors and initial memory match the PyTorch inputs,
and differences in predictions can affect later prompts and tracker memory.

The fixture omits display RGB frames, so the app shows progress without a
video preview during DAVIS replay. It scores the predicted masks against
the included DAVIS ground-truth masks outside the frame timer.

Use `meanMs` for mean tracking latency in milliseconds per frame and
`accuracy.meanObjectIoU` for region IoU against DAVIS ground truth. For timing
comparisons, keep the clip, build configuration, refinement interval, and
prewarm setting the same. The JSON's `runSettings` section groups the model
names, model source, requested Core ML compute units, build and device details,
input sizes, refinement interval, warmup steps, and prewarm status and pass
count. The same section appears in new demo, DAVIS, and live exports.

`frameSelection` records how input frames enter tracking. Replays process every
frame in the fixture, and live tracking uses the latest available camera frame.
`refinementInterval` is separate. At an interval of 3, DeAOT still tracks every
selected frame and runs DINO and EfficientViT-SAM every third frame. The other
frames use the tracker-only policy. Existing top-level JSON fields remain
available for benchmark analysis scripts.

See the [benchmark results index](benchmark%20results/README.md) for the recorded iPhone 13 Pro and iPhone 17 Pro Max (`iPhone18,2`) JSON outputs.

## Reproducing Paper Results

### 1. Mobile Validation, Prewarming, and On-Device Timing

1. Install the app models and bundled 45-frame `TrackingDemo` clip (`1001_3iEIq5HBY1s`, `640 × 360`, 3 objects) via `.venv-assets/bin/python scripts/assets.py download`.
2. Open `TinyMLApp.xcodeproj` in Xcode, select the **TinyMLApp** scheme, and set the Run build configuration to **Release**.
3. For DAVIS `blackswan` (`854 × 480`, 1 object), prepare and import `.benchmark-data/DAVIS-blackswan-benchmark` as described in [Run DAVIS on iPhone](#run-davis-on-iphone).
4. In the app's **Tracking** tab, configure **Tracking settings** (`CPU only`, `CPU + GPU`, `CPU + Neural Engine`, or `All compute units`; `Every frame` vs. `Every 3 frames`; **Pre-warm models (test)**; **Decouple demo/DAVIS refinement** / **Decouple live refinement (async)**), run **Run demo** or **Import DAVIS benchmark**, and tap **Export results JSON** to save the report.
5. Recorded device reports live under [`benchmark results/iphone13pro/`](benchmark%20results/iphone13pro/) and [`benchmark results/iphone17promax/`](benchmark%20results/iphone17promax/) (summarized in [`benchmark results/README.md`](benchmark%20results/README.md)).

### 2. Core ML Precision & Weight Compression (`coreML conversion/`)

Run these commands from the **TinyMLApp repo root** using `.venv-davis` (created in [Build the DAVIS fixture from a clean checkout](#build-the-davis-fixture-from-a-clean-checkout)):

- **Mixed-precision FP16 export & parity check:**

  ```sh
  .venv-davis/bin/python "coreML conversion/convert_fp16.py" --check
  ```

- **k-means palettization of DeAOT-T and EfficientViT-SAM L0 (`coreML conversion/palettized/`):**

  ```sh
  # Uniform bit-width sweeps (per-tensor and grouped-channel)
  .venv-davis/bin/python "coreML conversion/palettize_models.py" --bits 8 6 4 2 --mode kmeans
  .venv-davis/bin/python "coreML conversion/palettize_models.py" --bits 4 --mode kmeans --granularity per_grouped_channel --group-size 32

  # Selective sensitive-layer-preserving presets
  .venv-davis/bin/python "coreML conversion/palettize_models.py" --preset selective_6bit --fp16
  .venv-davis/bin/python "coreML conversion/palettize_models.py" --preset selective_4bit --fp16
  ```

- **Evaluate compressed package sizes and `TrackingDemo` IoU vs. PyTorch:**

  ```sh
  .venv-davis/bin/python "coreML conversion/benchmark_palettized.py" --cadence 1
  ```

  Outputs are written to `coreML conversion/palettized/*/sizes.json` and [`benchmark results/palettization_benchmark.json`](benchmark%20results/palettization_benchmark.json). *(Encoder-only Light HQ-SAM / EfficientViT-SAM L0 compression tables on DAVIS ground-truth box prompts and iPhone **Photo** tab latency were benchmarked separately via Xcode/Light HQ-SAM encoder packages.)*

### 3. Frame Skipping & Decoupled Refinement Studies

- **`TrackingDemo` Core ML schedule sweep & iPhone 17 Pro Max projections** (evaluates `every_1/2/3/5/10`, `smem_only`, `tracker_only`, `every_3/5 + iou_sam`, and `conf<0.90/0.93/0.95` schedules):

  ```sh
  .venv-davis/bin/python "coreML conversion/benchmark_frame_skipping.py"
  # Optional: also evaluate selective_6bit palettized packages
  .venv-davis/bin/python "coreML conversion/benchmark_frame_skipping.py" --selective-6bit
  ```

  Saves results to [`benchmark results/frame_skipping_benchmark.json`](benchmark%20results/frame_skipping_benchmark.json).

- **DAVIS 2017 `val` evaluation across all 13 schedules (30 sequences, 61 objects, 1,969 step frames):**
  Uses the resolution-agnostic `LightHQ-SMem` PyTorch pipeline (`../LightHQ-SMem`) and official `vos_metrics.py` $\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$, and VOTS $Q$ metrics, with stage-calibrated iPhone 17 Pro Max latency projections (accepts `--votst-root` if VOTSt `data-public/votst` is present):

  ```sh
  .venv-davis/bin/python "coreML conversion/benchmark_datasets_frame_skipping.py" \
    --davis-root ../final_project/hq-smem-deaot-sam-integrations/dmaot/datasets/DAVIS \
    --device mps --workers 3 \
    --output "benchmark results/davis_vost_frame_skipping.json"
  ```

  Saves results to [`benchmark results/davis_vost_frame_skipping.json`](benchmark%20results/davis_vost_frame_skipping.json).

- **Synchronous vs. decoupled asynchronous refinement (`RefinementCoordinator`):**
  Implemented in [`TinyMLApp/TrackingReplay.swift`](TinyMLApp/TrackingReplay.swift) (`decoupledRefinement: Bool`) and exposed in **Tracking settings** (`TrackingDemoView.swift` / `LiveTrackingView.swift`). Recorded Mac CPU-only Core ML replay (`sync_every1`, `sync_every3`, `decoupled_every1`) and simulated 30 fps `alwaysDiscardsLateVideoFrames` camera stream results are stored in [`benchmark results/decoupled_mac_profile.json`](benchmark%20results/decoupled_mac_profile.json).

### Upload assets to Google Drive (maintainer)

Run `python3 scripts/assets.py pack` while all local assets are present. Upload these
three generated files from `asset-uploads/`:

| Archive | Contents | Needed to build/run app? |
| --- | --- | --- |
| `app-models.zip` | All `.mlpackage` folders inside `TinyMLApp/`, including `Resources/` | Yes |
| `tracking-demo.zip` | Complete `TinyMLApp/TrackingDemo/` folder | Yes, for the bundled replay |
| `conversion-models.zip` | All `.mlpackage` folders inside `coreML conversion/` | No; optional conversion/validation assets |

For each Drive file, set General access to **Anyone with the link — Viewer**, copy
its sharing link, and paste it into the corresponding `url` field in
`assets-manifest.json`. Commit the script, manifest, README, and ignore rules.
The manifest lists every included package path. Keep full packages together;
uploading only `weight.bin` is insufficient. After changing models, repack and
upload the new archives so checksums match.

The ignore rules do not untrack assets already committed or remove them from Git
history. Before retrying a rejected push, remove the large assets from the
unpushed commits too. The packaging script intentionally does not rewrite history.

## set up app
- signing and capabilities -> automatically manage signing
- team -> can use apple ID for personal account
- accept defaults for personal team
- on iphone
  - Settings > Privacy & Security > Developer Mode -> on
  - General -> VPN & Device Management, then select your Developer App certificate to trust it
