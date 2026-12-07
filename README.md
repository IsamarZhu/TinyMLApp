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

### Run LVOS or DAVIS on iPhone

In **EfficientViT-SAM + DeAOT-T**, **Import LVOS benchmark** and **Import DAVIS
benchmark** open Files. The asset script sets up the bundled demo. LVOS and
DAVIS use separate prepared folders that you copy to the phone. Select the
folder containing `benchmark.json`. Use `KPDIQo5u-benchmark` for the 330-frame LVOS timing run or
`DAVIS-blackswan-benchmark` for the DAVIS latency and ground-truth IoU run.
These fixtures require preprocessed tensors and matching Core ML packages.
Ask for the prepared folder if you only have the raw dataset or a video.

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
