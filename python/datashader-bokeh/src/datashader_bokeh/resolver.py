"""Decide whether a plot's aggregation runs in the browser or on the server.

:func:`resolve` applies, in order:

1. policy: a dataset whose rows may not reach the client is always aggregated on the server;
2. reduction support: geometries and reductions the browser cannot aggregate yet go to the server;
3. the per-plot override, ``aggregation='client'|'server'`` (``'auto'`` goes on to the budget);
4. budget: the rows the browser can hold and aggregate interactively, from its capability report
   (:class:`~datashader_bokeh.capabilities.ClientCapabilities`), and the time to send them.

Without a server (static HTML export) the alternative to the client is a static image rendered
once at export time. Everything here is pure Python, so HoloViews and tests call it directly.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

from .capabilities import CAPABILITIES_VERSION, Bandwidth, ClientCapabilities

MODES = ("auto", "client", "server")

#: Reductions datashader-js aggregates in the browser, on every backend.
CLIENT_REDUCTIONS = frozenset({"count", "sum", "mean", "min", "max", "count_cat", "entropy", "purity"})
#: Reductions that count points per category.
CATEGORICAL_REDUCTIONS = frozenset({"count_cat", "entropy", "purity"})
#: Geometries datashader-js aggregates in the browser.
CLIENT_GEOMETRIES = frozenset({"points"})
#: Most categories a client count_cat aggregate may have (datashader-js ``MAX_CATEGORIES``).
CLIENT_MAX_CATEGORIES = 256


@dataclass(frozen=True)
class Limits:
    """Defaults the budget is computed from; pass a changed copy to :func:`resolve` to tune them.

    The interactive row counts come from the 1e8-point browser benchmark on the desktop
    (docs/notes/bench-1e8.md): at 1e7 rows WebGPU counts in 11 ms and means in 51 ms, WASM on one
    thread needs 64 to 74 ms, the JS CPU loop 240 ms. Each default keeps a full re-aggregation on a
    pan or zoom at roughly 50 ms or less.
    """

    #: Rows each backend aggregates interactively.
    webgpu_rows: int = 10_000_000
    wasm_rows: int = 5_000_000
    cpu_rows: int = 2_000_000
    #: Bytes per row each column takes on the wire after quantization.
    coordinate_bytes: int = 4
    value_bytes: int = 4
    code_bytes: int = 1
    #: Bytes per row each column takes once resident (f32 columns, codes widened to u32).
    resident_column_bytes: int = 4
    #: The tab holds the fetched columns, their f32 offset copies and the upload staging at once:
    #: at 1e8 rows the renderer process peaked at 6.2 GB for 1.3 GB of columns.
    memory_overhead: float = 4.0
    #: Share of ``navigator.deviceMemory`` the resident rows and their copies may use.
    memory_fraction: float = 0.5
    #: wasm32 addresses 4 GiB; leave room for the aggregate and the module.
    wasm_max_bytes: int = 3 * 2**30
    #: Longest acceptable time to send the rows to the browser.
    max_transfer_seconds: float = 5.0
    #: Bandwidth samples smaller than this are dominated by latency and connection set-up, so
    #: their estimate is multiplied by ``small_sample_discount``.
    min_sample_bytes: int = 2**20
    small_sample_discount: float = 0.5
    #: Chromium caps ``navigator.connection.downlink`` at 10 Mbps, so a hint at the cap is only a
    #: lower bound and does not limit the budget; a hint below it is a slow connection.
    network_information_cap_mbps: float = 10.0
    #: Rows sent before the browser has reported its capabilities, or into a static HTML export:
    #: what any browser aggregates on the JS CPU loop in a few tens of ms.
    unknown_client_rows: int = 1_000_000
    static_client_rows: int = 5_000_000


DEFAULT_LIMITS = Limits()


class AggregationError(ValueError):
    """An explicit ``aggregation`` choice that cannot be honoured."""


@dataclass(frozen=True)
class Budget:
    """How many rows one browser can take for one reduction, and what limits it.

    ``limited_by`` names the binding constraint: 'backend' (interactive speed), 'memory'
    (deviceMemory), 'gpu-binding' (WebGPU's per-column buffer limit), 'wasm-memory', 'transfer'
    (bandwidth against ``max_transfer_seconds``) or 'unknown' (no capability report).
    """

    max_rows: int
    limited_by: str
    backend: str | None
    transfer_bytes_per_row: int
    resident_bytes_per_row: int
    mbps: float | None = None


@dataclass(frozen=True)
class Decision:
    """Where to aggregate and why.

    ``mode`` is 'client', 'server' or 'static' (no server: render an image at export time).
    ``reason`` is the rule that decided: 'override', 'policy', 'reduction', 'budget',
    'no-capabilities' or 'static-export'. ``detail`` is a sentence for logs and tooltips.
    """

    mode: str
    reason: str
    detail: str
    rows: int
    budget: Budget | None = None

    @property
    def client(self) -> bool:
        return self.mode == "client"

    @property
    def transfer_bytes(self) -> int | None:
        return None if self.budget is None else self.rows * self.budget.transfer_bytes_per_row


def client_backend(capabilities: ClientCapabilities | None) -> str | None:
    """The datashader-js backend 'auto' picks in this browser: 'webgpu', 'wasm' or 'cpu'.

    A software WebGPU adapter (SwiftShader) is slower than WASM, so it counts as no WebGPU. A
    report newer than this module understands has no fields, so it counts as no report.
    """
    if capabilities is None or capabilities.version > CAPABILITIES_VERSION:
        return None
    if capabilities.hardware_webgpu:
        return "webgpu"
    if capabilities.wasm:
        return "wasm"
    return "cpu"


def unsupported(reduction: str, geometry: str = "points", ncat: int | None = None) -> str | None:
    """Why the browser cannot aggregate this, or None when it can."""
    if geometry not in CLIENT_GEOMETRIES:
        return f"the browser aggregates points only, not {geometry}"
    if reduction not in CLIENT_REDUCTIONS:
        return f"the browser has no {reduction} reduction"
    if reduction in CATEGORICAL_REDUCTIONS and ncat is not None and ncat > CLIENT_MAX_CATEGORIES:
        return f"{reduction} in the browser takes at most {CLIENT_MAX_CATEGORIES} categories, not {ncat}"
    return None


def _columns(reduction):
    """Columns besides x and y the browser needs: (values, codes)."""
    return reduction in ("sum", "mean", "min", "max"), reduction in CATEGORICAL_REDUCTIONS


def effective_mbps(
    capabilities: ClientCapabilities | None,
    limits: Limits = DEFAULT_LIMITS,
    measured: Bandwidth | None = None,
) -> float | None:
    """The bandwidth estimate to plan with, discounted when it came from a small sample.

    ``measured`` is what the browser timed receiving from this server (aggregates and rows); it
    wins over the capability report's estimate. The browser's network hint is only a weak prior:
    it is used until a measurement exists, never at or above Chromium's cap, and never for a
    page served from loopback, where it says nothing about the link.
    """
    bw = measured if _usable(measured) else None
    if bw is None and capabilities is not None and _usable(capabilities.bandwidth):
        bw = capabilities.bandwidth
        if bw.source == "network-information":
            if capabilities.loopback or bw.mbps >= limits.network_information_cap_mbps:
                return None
            return bw.mbps
    if bw is None:
        return None
    if bw.bytes is None or bw.bytes < limits.min_sample_bytes:
        return bw.mbps * limits.small_sample_discount
    return bw.mbps


def _usable(bw):
    return bw is not None and bw.mbps > 0 and math.isfinite(bw.mbps)


def client_budget(
    capabilities: ClientCapabilities | None,
    reduction: str = "count",
    *,
    extra_bytes_per_row: int = 0,
    limits: Limits = DEFAULT_LIMITS,
    measured: Bandwidth | None = None,
) -> Budget:
    """Most rows this browser can hold and aggregate with ``reduction`` within ``limits``.

    ``extra_bytes_per_row`` adds columns sent along for other uses, such as hover fields.
    ``measured`` is the throughput the browser reported receiving (see :func:`effective_mbps`).
    """
    has_values, has_codes = _columns(reduction)
    wire = 2 * limits.coordinate_bytes + has_values * limits.value_bytes + has_codes * limits.code_bytes
    wire += extra_bytes_per_row
    ncols = 2 + has_values + has_codes
    resident = ncols * limits.resident_column_bytes + extra_bytes_per_row
    backend = client_backend(capabilities)
    if backend is None:
        return Budget(limits.unknown_client_rows, "unknown", None, wire, resident)

    caps = [(getattr(limits, f"{backend}_rows"), "backend")]
    mem = capabilities.device_memory_bytes
    if mem is not None:
        caps.append((int(mem * limits.memory_fraction / (resident * limits.memory_overhead)), "memory"))
    if backend == "webgpu":
        binding = capabilities.webgpu.max_binding_bytes
        if binding is not None:
            caps.append((binding // limits.resident_column_bytes, "gpu-binding"))
    elif backend == "wasm":
        caps.append((limits.wasm_max_bytes // resident, "wasm-memory"))
    mbps = effective_mbps(capabilities, limits, measured)
    if mbps is not None:
        caps.append((int(mbps * 1e6 / 8 * limits.max_transfer_seconds / wire), "transfer"))
    max_rows, limited_by = min(caps, key=lambda c: c[0])
    return Budget(max(max_rows, 0), limited_by, backend, wire, resident, mbps)


def _row_count(rows):
    """``rows`` as an int, accepting NumPy integers such as ``df.shape[0]`` or a sum of lengths."""
    try:
        n = None if isinstance(rows, bool) else operator.index(rows)
    except TypeError:
        n = None
    if n is None or n < 0:
        raise ValueError(f"rows must be a non-negative integer, got {rows!r}")
    return n


def resolve(
    rows: int,
    *,
    reduction: str = "count",
    geometry: str = "points",
    ncat: int | None = None,
    capabilities: ClientCapabilities | None = None,
    aggregation: str = "auto",
    client_rows_allowed: bool = True,
    server: bool = True,
    extra_bytes_per_row: int = 0,
    limits: Limits = DEFAULT_LIMITS,
    measured: Bandwidth | None = None,
) -> Decision:
    """Decide where ``rows`` rows are aggregated with ``reduction``.

    ``client_rows_allowed=False`` is the dataset's policy that row-level data never leaves the
    server; it cannot be overridden, so ``aggregation='client'`` then raises
    :class:`AggregationError`, as it does for a reduction the browser lacks. ``server=False``
    is a static export: the server's part becomes a static image. ``capabilities`` is the
    browser's report, None before it arrives; resolve again once it does. ``measured`` is the
    throughput the browser reported receiving, preferred over the report's estimate.
    """
    if aggregation not in MODES:
        raise ValueError(f"aggregation must be one of {MODES}, got {aggregation!r}")
    rows = _row_count(rows)
    remote = "server" if server else "static"
    budget = client_budget(
        capabilities, reduction, extra_bytes_per_row=extra_bytes_per_row, limits=limits, measured=measured
    )

    def decide(mode, reason, detail):
        return Decision(mode, reason, detail, rows, budget)

    if not client_rows_allowed:
        if aggregation == "client":
            raise AggregationError("aggregation='client' sends rows to the browser, which this dataset forbids")
        return decide(remote, "policy", "the dataset's rows may not leave the server")
    why = unsupported(reduction, geometry, ncat)
    if why is not None:
        if aggregation == "client":
            raise AggregationError(f"aggregation='client' is not possible: {why}")
        return decide(remote, "reduction", why)
    if aggregation == "client":
        return decide("client", "override", "aggregation='client' was requested")
    if aggregation == "server":
        return decide(remote, "override", "aggregation='server' was requested")

    if not server:
        if rows <= limits.static_client_rows:
            return decide("client", "static-export", f"{rows} rows fit a static export")
        return decide(
            "static",
            "static-export",
            f"{rows} rows exceed the {limits.static_client_rows} a static export embeds",
        )
    if budget.backend is None:
        mode = "client" if rows <= budget.max_rows else "server"
        return decide(
            mode,
            "no-capabilities",
            f"no capability report yet; {rows} rows against {budget.max_rows} for an unknown browser",
        )
    mode = "client" if rows <= budget.max_rows else "server"
    return decide(
        mode,
        "budget",
        f"{rows} rows against a budget of {budget.max_rows} on {budget.backend} (limited by {budget.limited_by})",
    )


def resolve_for(renderer, rows: int, **kwargs) -> Decision:
    """:func:`resolve` with a ``DatashaderRenderer``'s reduction, categories, capabilities and throughput."""
    kwargs.setdefault("reduction", renderer.agg)
    if renderer.agg in CATEGORICAL_REDUCTIONS and renderer.categories is not None:
        kwargs.setdefault("ncat", len(renderer.categories))
    kwargs.setdefault("capabilities", renderer.client_capabilities)
    kwargs.setdefault("measured", renderer.measured_bandwidth)
    return resolve(rows, **kwargs)
