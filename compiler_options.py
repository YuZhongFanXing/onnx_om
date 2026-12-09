"""Resolve explicit compiler settings without loading a model or invoking ATC."""

from pathlib import Path

COMPONENT_DEFAULTS = {
    "ATC_INPUT_FORMAT": "ND",
    "ATC_PRECISION_MODE": "allow_fp32_to_fp16",
}


def fusion_file(value, option):
    """Resolve a requested fusion file, rejecting missing files before compilation."""
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{option} does not exist or is not a file: {path}")
    return path


def component_environment(environment):
    """Capture component defaults and caller overrides for a reproducible plan."""
    selected = {key: environment.get(key) or default for key, default in COMPONENT_DEFAULTS.items()}
    if environment.get("SOC_VERSION"):
        selected["SOC_VERSION"] = environment["SOC_VERSION"]
    host_os = environment.get("ATC_HOST_ENV_OS")
    host_cpu = environment.get("ATC_HOST_ENV_CPU")
    if bool(host_os) != bool(host_cpu):
        raise ValueError("ATC_HOST_ENV_OS and ATC_HOST_ENV_CPU must be set together")
    if host_os:
        selected["ATC_HOST_ENV_OS"] = host_os
        selected["ATC_HOST_ENV_CPU"] = host_cpu
    fusion = fusion_file(environment.get("ATC_FUSION_SWITCH_FILE"), "ATC_FUSION_SWITCH_FILE")
    if fusion is not None:
        selected["ATC_FUSION_SWITCH_FILE"] = str(fusion)
    return selected
