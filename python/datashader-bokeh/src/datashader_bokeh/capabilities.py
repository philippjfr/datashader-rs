"""The capability report a browser sends on connect, parsed for deciding where aggregation runs.

datashader-js's ``capabilities()`` produces the report and ``DatashaderRenderer.capabilities``
carries it to Python. Parsing is lenient: unknown keys are ignored and missing or malformed
values become None, so a resolver can fall back to its defaults field by field.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

#: The report version this module understands (datashader-js ``CAPABILITIES_VERSION``).
CAPABILITIES_VERSION = 1


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def _pos(value):
    value = _num(value)
    return value if value is not None and value > 0 else None


def _bool(value):
    return value if isinstance(value, bool) else None


def _str(value):
    return value if isinstance(value, str) and value else None


def _map(value):
    return value if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class GpuAdapter:
    """The WebGPU adapter: identity, features and limits (bytes for the size limits)."""

    vendor: str | None = None
    architecture: str | None = None
    device: str | None = None
    description: str | None = None
    is_fallback_adapter: bool = False
    features: tuple[str, ...] = ()
    limits: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def from_report(cls, report: Mapping[str, Any]) -> GpuAdapter:
        limits = {k: v for k, v in _map(report.get("limits")).items() if isinstance(k, str) and _pos(v) is not None}
        features = report.get("features")
        return cls(
            vendor=_str(report.get("vendor")),
            architecture=_str(report.get("architecture")),
            device=_str(report.get("device")),
            description=_str(report.get("description")),
            is_fallback_adapter=report.get("is_fallback_adapter") is True,
            features=tuple(f for f in features if isinstance(f, str)) if isinstance(features, (list, tuple)) else (),
            limits=MappingProxyType(limits),
        )

    @property
    def max_binding_bytes(self) -> int | None:
        """Largest buffer one kernel binding can address: caps points per column and grid size."""
        sizes = [self.limits.get(k) for k in ("max_storage_buffer_binding_size", "max_buffer_size")]
        sizes = [int(s) for s in sizes if s is not None]
        return min(sizes) if sizes else None


@dataclass(frozen=True)
class Bandwidth:
    """Download speed from the server, in megabits per second, and how it was estimated.

    ``source`` is 'measured' (a timed probe download), 'resource-timing' (the page's own
    downloads), 'network-information' (the browser's hint, capped at 10 Mbps in Chromium) or
    'received' (what the browser timed receiving from this server, see
    ``DatashaderRenderer.measured_bandwidth``).
    """

    mbps: float
    source: str
    bytes: int | None = None
    ms: float | None = None

    @classmethod
    def from_report(cls, report: Mapping[str, Any]) -> Bandwidth | None:
        mbps = _num(report.get("mbps"))
        if mbps is None or mbps <= 0:
            return None
        nbytes = _pos(report.get("bytes"))
        return cls(
            mbps=float(mbps),
            source=_str(report.get("source")) or "unknown",
            bytes=None if nbytes is None else int(nbytes),
            ms=_num(report.get("ms")),
        )

    def seconds(self, nbytes: int) -> float:
        """Estimated time to send ``nbytes`` to the browser."""
        return nbytes * 8 / (self.mbps * 1e6)


@dataclass(frozen=True)
class ClientCapabilities:
    """What one browser can aggregate locally, from its datashader-js capability report.

    A report with a newer ``version`` than :data:`CAPABILITIES_VERSION` keeps only
    ``version`` and ``raw``: its keys may mean something else, so every field is unknown.
    """

    version: int
    webgpu: GpuAdapter | None = None
    device_memory_gb: float | None = None
    js_heap_limit_bytes: int | None = None
    hardware_concurrency: int | None = None
    cross_origin_isolated: bool | None = None
    wasm: bool | None = None
    wasm_simd: bool | None = None
    wasm_threads: bool | None = None
    backends: tuple[str, ...] = ()
    bandwidth: Bandwidth | None = None
    network: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    user_agent: str | None = None
    #: The page was served from a loopback address, so the browser's network hint does not
    #: describe the link to the server.
    loopback: bool | None = None
    raw: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)

    @classmethod
    def from_report(cls, report: Mapping[str, Any]) -> ClientCapabilities:
        if not isinstance(report, Mapping):
            raise TypeError(f"a capability report is a mapping, got {type(report).__name__}")
        version = _num(report.get("version"))
        if version is None or int(version) != version or version < 1:
            raise ValueError(f"capability report without a valid version: {report.get('version')!r}")
        version = int(version)
        raw = MappingProxyType(dict(report))
        if version > CAPABILITIES_VERSION:
            return cls(version=version, raw=raw)
        gpu = report.get("webgpu")
        wasm = _map(report.get("wasm"))
        bandwidth = report.get("bandwidth")
        heap = _pos(report.get("js_heap_limit_bytes"))
        cores = _pos(report.get("hardware_concurrency"))
        backends = report.get("backends")
        return cls(
            version=version,
            webgpu=GpuAdapter.from_report(gpu) if isinstance(gpu, Mapping) else None,
            device_memory_gb=_pos(report.get("device_memory_gb")),
            js_heap_limit_bytes=None if heap is None else int(heap),
            hardware_concurrency=None if cores is None else int(cores),
            cross_origin_isolated=_bool(report.get("cross_origin_isolated")),
            wasm=_bool(wasm.get("available")),
            wasm_simd=_bool(wasm.get("simd")),
            wasm_threads=_bool(wasm.get("threads")),
            backends=tuple(b for b in backends if isinstance(b, str)) if isinstance(backends, (list, tuple)) else (),
            bandwidth=Bandwidth.from_report(bandwidth) if isinstance(bandwidth, Mapping) else None,
            network=MappingProxyType(dict(_map(report.get("network")))),
            user_agent=_str(report.get("user_agent")),
            loopback=_bool(report.get("loopback")),
            raw=raw,
        )

    @property
    def hardware_webgpu(self) -> bool:
        """WebGPU on a real GPU, not a software fallback adapter."""
        return self.webgpu is not None and not self.webgpu.is_fallback_adapter

    @property
    def device_memory_bytes(self) -> int | None:
        """``navigator.deviceMemory`` in bytes: a lower bound, since browsers cap it (at 8 GiB in older Chromium)."""
        gb = self.device_memory_gb
        return None if gb is None else int(gb * 2**30)

    def transfer_seconds(self, nbytes: int) -> float | None:
        """Estimated time to send ``nbytes`` to this browser, or None without a bandwidth estimate."""
        return None if self.bandwidth is None else self.bandwidth.seconds(nbytes)
