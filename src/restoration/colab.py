"""One-call environment setup for the Google Colab notebooks.

Layout on Colab::

    /content/drive/MyDrive/<drive_dir>/aai521_dataset.tar   (uploaded once; see pack_dataset.py)
    /content/drive/MyDrive/<drive_dir>/checkpoints/         (persists across sessions)
    /content/aai521_data/                                    (fast local copy, per session)

Usage in a notebook (after ``pip install -e .``)::

    from restoration import colab
    colab.setup()
"""

from __future__ import annotations

import os
import shutil
import tarfile
import time
from pathlib import Path

from restoration.config import CHECKPOINT_ROOT_ENV, DATA_ROOT_ENV, FEEDBACK_PATH_ENV

LOCAL_DATA = Path("/content/aai521_data")
LOCAL_HF_CACHE = Path("/content/hf_cache")
DRIVE_ROOT = Path("/content/drive/MyDrive")


def in_colab() -> bool:
    """True when running inside Google Colab."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def setup(
    drive_dir: str = "aai521",
    archive: str = "aai521_dataset.tar",
    require_dataset: bool = True,
) -> dict[str, str]:
    """Mount Drive, stage the dataset on local disk and point env vars at it.

    Idempotent: re-running in the same session skips the copy/extract.
    Outside Colab it is a no-op that reports the current configuration, so the same
    notebook runs locally.

    Args:
        drive_dir: Folder under ``MyDrive`` holding the archive and checkpoints.
        archive: Dataset archive file name produced by ``scripts/pack_dataset.py``.
        require_dataset: If ``False``, skip extracting the dataset archive when it is
            absent on Drive (useful when launching only the web app on Colab).

    Returns:
        The resolved data, checkpoint, and feedback paths.
    """
    if not in_colab():
        from restoration.config import checkpoint_root, data_root, feedback_path

        return {
            "data_root": str(data_root()),
            "checkpoint_root": str(checkpoint_root()),
            "feedback_path": str(feedback_path()),
        }

    from google.colab import drive

    drive.mount("/content/drive")
    base = DRIVE_ROOT / drive_dir
    ckpt = base / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    fb_file = base / "outputs" / "user_feedback.csv"
    fb_file.parent.mkdir(parents=True, exist_ok=True)
    os.environ[DATA_ROOT_ENV] = str(LOCAL_DATA)
    os.environ[CHECKPOINT_ROOT_ENV] = str(ckpt)
    os.environ.setdefault(FEEDBACK_PATH_ENV, str(fb_file))
    # Keep HF cache on fast local VM disk: Google Drive FUSE breaks HF cache symlinks
    # and can serve 0-byte weight files; downloading pretrained weights takes ~35s.
    os.environ.setdefault("HF_HOME", str(LOCAL_HF_CACHE))

    marker = LOCAL_DATA / ".extracted"
    if not marker.exists():
        src = base / archive
        if not src.is_file():
            if not require_dataset:
                LOCAL_DATA.mkdir(parents=True, exist_ok=True)
                print(
                    f"Skipping dataset extraction ({src} not found; require_dataset=False). "
                    "Web app inference only needs model weights."
                )
            else:
                raise FileNotFoundError(
                    f"{src} not found. Run scripts/pack_dataset.py locally and upload the tar "
                    f"to MyDrive/{drive_dir}/, or run scripts/download_data.py in Colab."
                )
        else:
            start = time.time()
            LOCAL_DATA.mkdir(parents=True, exist_ok=True)
            local_tar = Path("/content") / archive
            shutil.copyfile(src, local_tar)
            with tarfile.open(local_tar) as tar:
                tar.extractall(LOCAL_DATA, filter="data")
            local_tar.unlink()
            marker.touch()
            print(f"Dataset staged to {LOCAL_DATA} in {time.time() - start:.0f}s")
    return {
        "data_root": str(LOCAL_DATA),
        "checkpoint_root": str(ckpt),
        "feedback_path": str(os.environ[FEEDBACK_PATH_ENV]),
    }
