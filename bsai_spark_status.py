"""BSAI Spark-H3 diagnostics.

This module is a read-only companion of the upstream Spark-H3 nodes. It never
patches a model and never imports a CUDA kernel at module import time, so it
stays safe on machines without a compatible GPU.
"""

from __future__ import annotations

import importlib.metadata

import torch

SUPPORTED_ARCHITECTURES = {
    (8, 6): "sm86",
    (8, 9): "sm89",
    (12, 0): "sm120",
}


def _installed_version() -> str | None:
    try:
        return importlib.metadata.version("spark-h3-kitchen")
    except importlib.metadata.PackageNotFoundError:
        return None


def _installed_arch(version: str | None) -> str:
    if not version:
        return "none"
    local = version.split("+", 1)[1] if "+" in version else ""
    for tag in ("sm120", "sm89", "sm86"):
        if tag in local:
            return tag
    return "unknown"


def _device_arch() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability())
    except Exception:
        return None


class BSAIH3SparkKernelStatus:
    """Report which Spark kernel is installed and whether it matches this GPU."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("kernel", "arch", "report")
    FUNCTION = "status"
    CATEGORY = "BSAI/Attention"
    OUTPUT_NODE = True

    def status(self):
        version = _installed_version()
        installed = _installed_arch(version)
        capability = _device_arch()
        target = SUPPORTED_ARCHITECTURES.get(capability) if capability else None

        lines = [
            f"kernel: {version or 'not installed'}",
            f"installed_arch: {installed}",
            (
                f"device: SM{capability[0]}{capability[1]}"
                if capability
                else "device: no CUDA device"
            ),
            f"device_arch: {target or 'unsupported (dense fallback)'}",
        ]

        ready = bool(version and target and installed == target)
        if ready:
            try:
                from spark_h3_kitchen.backends import cuda as spark_cuda

                native = getattr(getattr(spark_cuda, "_C", None), "spark_attn", None)
                int8_ok = bool(
                    getattr(
                        __import__("spark_h3_kitchen"),
                        "int8_attention_is_available",
                        lambda: False,
                    )()
                )
                lines.append(f"spark_attn: {callable(spark_cuda.spark_attn)}")
                lines.append(f"native_entry: {callable(native)}")
                lines.append(f"int8_attention: {int8_ok}")
            except Exception as error:  # pragma: no cover - diagnostics only
                ready = False
                lines.append(f"probe_error: {error}")
        lines.append(f"ready: {ready}")
        if not ready and target is None and capability:
            lines.append(
                "note: no Spark kernel exists for this compute capability; "
                "the Auto node falls back to dense attention."
            )

        report = "\n".join(lines)
        return (version or "none", target or installed, report)


NODE_CLASS_MAPPINGS = {"BSAIH3SparkKernelStatus": BSAIH3SparkKernelStatus}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAIH3SparkKernelStatus": "BSAI H3 Spark Kernel Status"
}
