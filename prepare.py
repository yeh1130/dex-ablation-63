"""Verify local inputs or install the pinned simulation assets and Hand 2 layout reference."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from protocol import HAND2_REFERENCE, HAND2_SHA, ROOT, manifest

REFERENCE_URL = (
    "https://github.com/CumulusAlpha/Dex-Supermimic/releases/download/"
    "pretrained-wuji-v2/model_hand2_reorient_8000.pt"
)


DEX_ZIP = (
    "https://codeload.github.com/CumulusAlpha/Dex-Supermimic/zip/"
    "64284e1c6171bcc4c636adf3fb877184fb3229fe"
)
WUJI_ZIP = (
    "https://github.com/wuji-technology/wuji-mjlab/releases/download/"
    "v2026.10.22/wuji-mjlab-v2026.10.22-assets.zip"
)
WUJI_SHA = "3a2cc3362a2aec1df6db8ec1b4007174d2ccbf7595c968e33e2b542548d53654"
CLIP_MARKER = "/pen_spin/data/rawdata/clips/"


def assets():
    for line in (ROOT / "experiment.sha256").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if name.endswith((".STL", ".png", ".npz")):
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "dex_hand":
                raise ValueError(f"Unsafe asset path: {name}")
            yield path, expected


def install_assets(download):
    missing = {}
    for path, expected in assets():
        dest = ROOT / path
        if dest.is_file():
            if digest(dest) != expected:
                raise ValueError(f"Existing asset differs from experiment.sha256: {path}")
            continue
        if not download:
            raise FileNotFoundError(f"Missing {path}. Run python prepare.py --download.")
        url = WUJI_ZIP if path.suffix == ".npz" else DEX_ZIP
        missing.setdefault(url, []).append((path, expected))
    for url, entries in missing.items():
        print(f"Fetching {len(entries)} assets from {url}", flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            local = Path(tmp) / "bundle.zip"
            with urlopen(url, timeout=180) as src, local.open("wb") as out:
                shutil.copyfileobj(src, out)
            if url == WUJI_ZIP and digest(local) != WUJI_SHA:
                raise ValueError("Unexpected checksum for Wuji release archive")
            with ZipFile(local) as archive:
                index = {}
                for item in archive.infolist():
                    if item.is_dir():
                        continue
                    if url == WUJI_ZIP:
                        if CLIP_MARKER not in item.filename:
                            continue
                        key = item.filename.split(CLIP_MARKER, 1)[1]
                    else:
                        key = item.filename.partition("/")[2]
                    index[key] = item
                for path, expected in entries:
                    key = (path.as_posix().split(CLIP_MARKER, 1)[1] if url == WUJI_ZIP
                           else path.relative_to("dex_hand").as_posix())
                    data = archive.read(index[key])
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f"Unexpected SHA-256 for {path}")
                    dest = ROOT / path
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    staged = Path(tmp) / "asset"
                    staged.write_bytes(data)
                    os.replace(staged, dest)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_reference(path):
    if digest(path) != HAND2_SHA:
        raise ValueError(f"Unexpected SHA-256 for {path}. Expected {HAND2_SHA}.")


def fetch_reference():
    if HAND2_REFERENCE.exists():
        check_reference(HAND2_REFERENCE)
        return
    HAND2_REFERENCE.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HAND2_REFERENCE.parent) as temp:
        dest = Path(temp) / HAND2_REFERENCE.name
        with urlopen(REFERENCE_URL, timeout=120) as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out)
        check_reference(dest)
        os.replace(dest, HAND2_REFERENCE)


def check_inputs():
    install_assets(download=False)
    frozen = json.loads((ROOT / "manifest.json").read_text())
    if frozen["training"] != manifest():
        raise ValueError("Training plan differs from manifest.json")
    if not HAND2_REFERENCE.is_file():
        raise FileNotFoundError("Run python prepare.py --download before the full campaign.")
    check_reference(HAND2_REFERENCE)
    from dex_supermimic.tasks.pen_spin.tooling.clip_store import discover_clip_groups
    clips = ROOT / "dex_hand/src/dex_supermimic/tasks/pen_spin/data/rawdata/clips"
    groups = discover_clip_groups(clips, verify_hashes=True)
    count = sum(len(group.clips) for group in groups)
    if count != 40:
        raise ValueError(f"Expected 40 catalog clips, found {count}")
    print(f"Validated {len(frozen['training'])} runs, {count} clips and Hand 2 reference.")


def selected_gpus():
    """Resolve CUDA_VISIBLE_DEVICES as indices or unambiguous UUIDs."""
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    devices = dict(tuple(s.strip() for s in line.split(",")) for line in lines)
    selection = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(devices))
    selected = []
    for item in selection.split(","):
        name = item.strip()
        matches = [uid for index, uid in devices.items() if name == index or (name.startswith("GPU-") and uid.startswith(name))]
        if len(matches) != 1 or matches[0] in selected:
            raise ValueError(f"Invalid or duplicate GPU selector: {name!r}")
        selected.append(matches[0])
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Install missing meshes, textures, pen clips and the Hand 2 reference")
    args = parser.parse_args()
    if args.download:
        install_assets(download=True)
        fetch_reference()
    check_inputs()
