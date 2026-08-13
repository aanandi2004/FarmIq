"""
Hugging Face Hub model + metadata downloader for FarmIQ backend.

Runs at app startup and at inference-time (for missing crops) if:
  - Settings.huggingface_repo_id is set (any alias: HUGGINGFACE_REPO_ID / HF_MODEL_REPO_ID / MODEL_REPO_ID).
  - `huggingface-hub` package is installed (listed in backend/requirements.txt).

Behaviour:
  1. On `ensure_all_models(repo_id=None, token=None)`, for every crop in Settings.supported_crops
     download `{crop}.keras` and `{crop}.json` unless they already exist on disk.
  2. Never overwrites existing files — once a model is cached locally, HF is never hit for it.
  3. Downloaded files are placed under Settings.saved_models_dir / Settings.model_metadata_dir
     (the same directories used by inference.py).
  4. Token is used for private repos; left as None for public repos.

Errors are logged but never raised (missing models will still fail later with ModelUnavailableError,
which is the user-visible /predict 503). Download failures never take the API startup down.
"""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# file suffix -> target directory (resolved from Settings at call-time)
_MODEL_SUFFIX = ".keras"
_META_SUFFIX = ".json"


@dataclass
class DownloadReport:
    repo_id: Optional[str]
    attempted_crops: List[str] = field(default_factory=list)
    downloaded_files: List[str] = field(default_factory=list)
    already_present: List[str] = field(default_factory=list)
    failed_files: Dict[str, str] = field(default_factory=dict)  # filename -> error message
    token_configured: bool = False

    def summary(self) -> str:
        if not self.repo_id:
            return "HF repo not configured; no downloads attempted."
        return (
            f"repo={self.repo_id} "
            f"downloaded={len(self.downloaded_files)} "
            f"already_present={len(self.already_present)} "
            f"failed={len(self.failed_files)}"
        )


def _install_login(token: Optional[str]) -> None:
    try:
        from huggingface_hub import login
    except ImportError:
        return
    if not token:
        return
    try:
        login(token=token, add_to_git_credential=False)
    except Exception as ex:
        logger.info("HF login failed (continuing anonymously): %s", ex)


def _download_one(repo_id: str, filename: str, target: Path, token: Optional[str]) -> bool:
    """Return True if file was freshly downloaded, False if already present, raises on error."""
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        logger.debug("HF skip %s -> already present at %s", filename, target)
        return False
    cached = hf_hub_download(repo_id=repo_id, filename=filename, token=token or None)
    shutil.copy2(cached, target)
    return True


def ensure_all_models(
    repo_id: Optional[str],
    token: Optional[str],
    supported_crops: List[str],
    saved_models_dir: Path,
    model_metadata_dir: Path,
) -> DownloadReport:
    """
    Download every crop's model + metadata from the HF Hub repo if not already on disk.
    Safe to call at app startup and idempotent on subsequent restarts.
    """
    report = DownloadReport(repo_id=repo_id, token_configured=bool(token))
    if not repo_id:
        logger.info("HF: no HUGGINGFACE_REPO_ID set; skipping model download pass.")
        return report
    repo_id = repo_id.strip()
    if not repo_id:
        logger.warning("HF: repo id env var set but empty; skipping.")
        return report
    token_v = (token or "").strip() or None
    _install_login(token_v)

    saved_models_dir = Path(saved_models_dir)
    model_metadata_dir = Path(model_metadata_dir)

    for crop in supported_crops:
        crop_l = crop.strip().lower()
        if not crop_l:
            continue
        report.attempted_crops.append(crop_l)
        for fname in (f"{crop_l}{_MODEL_SUFFIX}", f"{crop_l}{_META_SUFFIX}"):
            target_dir = saved_models_dir if fname.endswith(_MODEL_SUFFIX) else model_metadata_dir
            target = target_dir / fname
            try:
                fresh = _download_one(repo_id, fname, target, token_v)
                if fresh:
                    report.downloaded_files.append(fname)
                    logger.info("HF downloaded %s/%s -> %s", repo_id, fname, target)
                else:
                    report.already_present.append(fname)
            except Exception as ex:
                logger.warning("HF download failed %s/%s: %s", repo_id, fname, ex)
                report.failed_files[fname] = str(ex)
    logger.info("HF download pass done: %s", report.summary())
    return report
