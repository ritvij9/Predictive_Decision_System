"""Model bundle persistence with metadata, integrity verification and environment capture.

Model files are joblib (pickle) files: loading one executes code. Only load bundles you
produced yourself; the SHA-256 recorded in the metadata file guards against corruption and
accidental substitution, not against a malicious author.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib

from . import __version__
from .config import QualityConfig
from .data import DataIntegrityError, sha256_file
from .decision import DecisionPolicy
from .modeling import CreditRiskModel

LOGGER = logging.getLogger(__name__)
MODEL_FILENAME = "credit_risk_model.joblib"
METADATA_FILENAME = "credit_risk_model.metadata.json"
BUNDLE_FORMAT = 1
TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "PyYAML")


def environment_info() -> dict[str, Any]:
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(),
            "package_version": __version__, "packages": packages}


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


@dataclass
class ModelBundle:
    model: CreditRiskModel
    policy: DecisionPolicy
    numeric: list[str]
    categorical: list[str]
    exposure_column: str
    quality: QualityConfig
    reference: dict[str, Any]
    reason_text: dict[str, str]
    reason_top_k: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return self.model.features


def save_bundle(bundle: ModelBundle, directory: str | Path) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILENAME
    meta_path = directory / METADATA_FILENAME
    payload = {"bundle_format": BUNDLE_FORMAT, "bundle": bundle}
    joblib.dump(payload, model_path, compress=3)
    meta = {**bundle.metadata, "bundle_format": BUNDLE_FORMAT, "model_file": MODEL_FILENAME,
            "model_sha256": sha256_file(model_path), "features": bundle.features,
            "decision_policy": bundle.policy.to_dict()}
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    bundle.metadata = meta
    return model_path, meta_path


def load_bundle(model_path: str | Path, verify: bool = True) -> ModelBundle:
    model_path = Path(model_path)
    if model_path.is_dir():
        model_path = model_path / MODEL_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    meta_path = model_path.with_name(METADATA_FILENAME)
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if verify:
        if not meta:
            raise DataIntegrityError(f"Metadata file missing next to {model_path}; refusing to "
                                     "load an unverified model (pass verify=False to override).")
        actual = sha256_file(model_path)
        if actual != meta.get("model_sha256"):
            raise DataIntegrityError(f"Model file digest {actual} does not match metadata.")
    payload = joblib.load(model_path)
    if not isinstance(payload, dict) or payload.get("bundle_format") != BUNDLE_FORMAT:
        raise ValueError("Unsupported or corrupt model bundle.")
    bundle: ModelBundle = payload["bundle"]
    trained_with = (meta.get("environment") or {}).get("packages", {}).get("scikit-learn")
    current = environment_info()["packages"]["scikit-learn"]
    if trained_with and trained_with != current:
        LOGGER.warning("Model trained with scikit-learn %s but %s is installed; predictions "
                       "may differ. Re-train or install the locked versions.", trained_with,
                       current)
    bundle.metadata = meta or bundle.metadata
    return bundle
