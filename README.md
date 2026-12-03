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

This restores complete model packages and tracking data to the paths expected by Xcode.
Downloads are verified against SHA-256 checksums in `assets-manifest.json`.
Existing asset folders are preserved unless you pass `--force`.
Add `--include-conversion` to also download the models used by the conversion scripts:

```sh
.venv-assets/bin/python scripts/assets.py download --include-conversion
```

To replace asset folders in an existing checkout, add `--force`.
Alternatively, download the ZIP files from Drive and extract them at the repository
root; each archive already contains the correct folder structure. Then open the
Xcode project and build.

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
