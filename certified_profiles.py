"""Load bounded, evidence-backed ATC export profiles."""

import json
import platform
import re
import shutil
from pathlib import Path

from export_contract import ContractViolation


ROOT = Path(__file__).resolve().parent
PROFILES = ROOT / "certified-profiles.json"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
TARGET_KEYS = ("soc", "cann", "host_os", "host_cpu")
ROLE_KEYS = ("feature_input", "token_input")


def _sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _evidence_valid(items):
    if not isinstance(items, list) or not items:
        return False
    for item in items:
        if not isinstance(item, dict) or item.get("atc_returncode") != 0:
            return False
        if not _sha(item.get("om_sha256")) or not _sha(item.get("atc_report_sha256")):
            return False
        assets = item.get("source_assets")
        if not isinstance(assets, list) or not assets:
            return False
        if any(not isinstance(asset, dict) or not _sha(asset.get("sha256")) for asset in assets):
            return False
    return True


def load_profile(profile_id, profiles=None):
    """Select one evidence-backed profile, without trusting model filenames or weights."""
    if profiles is None:
        manifest = json.loads(PROFILES.read_text())
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("profiles"), list):
            raise ValueError("Invalid certified-profiles.json schema")
        profiles = manifest["profiles"]
    matches = [item for item in profiles if item.get("id") == profile_id]
    if len(matches) != 1:
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Unknown or duplicate profile: {profile_id}")
    profile = matches[0]
    required = ("id", "group", "exporter", "exporter_revision", "contract_sha256",
                "graph_signature", "input_shape", "primary_output", "target",
                "compile_environment")
    if any(key not in profile for key in required):
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Incomplete profile: {profile_id}")
    if not _sha(profile["contract_sha256"]) or not _sha(profile["graph_signature"]):
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Invalid profile signature: {profile_id}")
    if any(not isinstance(profile[key], str) or not profile[key] for key in
           ("id", "group", "exporter", "exporter_revision", "input_shape", "primary_output")):
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Invalid profile identity or interface: {profile_id}")
    if sum(key in profile for key in ROLE_KEYS) != 1:
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Profile needs one primary input role: {profile_id}")
    target = profile["target"]
    settings = profile["compile_environment"]
    if not isinstance(target, dict) or not isinstance(settings, dict) or any(
        key not in target or not isinstance(target[key], str) or not target[key]
        for key in TARGET_KEYS
    ):
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Incomplete target: {profile_id}")
    for target_key, setting_key in (("soc", "SOC_VERSION"), ("host_os", "ATC_HOST_ENV_OS"),
                                    ("host_cpu", "ATC_HOST_ENV_CPU")):
        if settings.get(setting_key) != target[target_key]:
            raise ContractViolation("UNSUPPORTED_PROFILE", f"Profile target differs from ATC settings: {profile_id}")
    if any(not isinstance(settings.get(key), str) or not settings[key] for key in
           ("ATC_INPUT_FORMAT", "ATC_PRECISION_MODE")):
        raise ContractViolation("UNSUPPORTED_PROFILE", f"Incomplete ATC settings: {profile_id}")
    if profile.get("allow_unproven_shapes", False) and profile["group"] not in {
        "ctc", "parallel-acoustic", "text-encoder"
    }:
        raise ContractViolation("UNSUPPORTED_PROFILE", "Unproven shape mode is unavailable for this group")
    if not _evidence_valid(profile.get("evidence")):
        raise ContractViolation("UNVERIFIED_PROFILE", f"Profile has no valid ATC evidence: {profile_id}")
    return profile


def check_installed_cann(expected):
    """Require the certified CANN version before sending a model to ATC."""
    import os

    root = os.environ.get("ASCEND_TOOLKIT_HOME")
    atc = shutil.which("atc")
    if atc is None:
        raise ContractViolation("TARGET_CANN", "ATC is unavailable")
    if root is None:
        root = str(Path(atc).parent.parent)
    toolkit = Path(root).absolute()
    if not Path(atc).absolute().is_relative_to(toolkit):
        raise ContractViolation("TARGET_CANN", f"ATC is outside ASCEND_TOOLKIT_HOME: {atc}")
    info = toolkit / f"{platform.machine()}-linux" / "ascend_toolkit_install.info"
    if not info.is_file():
        raise ContractViolation("TARGET_CANN", f"Cannot verify CANN version: {info}")
    version = next((line.removeprefix("version=").strip() for line in info.read_text().splitlines()
                    if line.startswith("version=")), None)
    if version != expected:
        raise ContractViolation("TARGET_CANN", f"CANN {version or 'unknown'} does not match profile {expected}")
    return version
