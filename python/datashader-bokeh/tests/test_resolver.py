"""The aggregation resolver: policy, reduction support and budget on a decision table."""

import dataclasses

import numpy as np
import pytest

from datashader_bokeh import ClientCapabilities, DatashaderRenderer
from datashader_bokeh.capabilities import Bandwidth
from datashader_bokeh.resolver import (
    DEFAULT_LIMITS,
    AggregationError,
    client_backend,
    client_budget,
    effective_mbps,
    resolve,
    resolve_for,
)

GPU = {"vendor": "nvidia", "is_fallback_adapter": False, "limits": {"max_storage_buffer_binding_size": 2**31 - 4}}
FAST = {"mbps": 1000.0, "bytes": 8 * 2**20, "source": "measured"}


def caps(**report):
    base = {
        "version": 1,
        "webgpu": GPU,
        "device_memory_gb": 8,
        "wasm": {"available": True, "simd": True, "threads": False},
        "bandwidth": FAST,
    }
    return ClientCapabilities.from_report({**base, **report})


WEBGPU = caps()
WASM = caps(webgpu=None)
SOFTWARE_GPU = caps(webgpu={**GPU, "is_fallback_adapter": True})
CPU = caps(webgpu=None, wasm={"available": False})
SLOW = caps(bandwidth={"mbps": 10.0, "bytes": 8 * 2**20, "source": "measured"})
SMALL_MEMORY = caps(device_memory_gb=0.25)
SMALL_BINDING = caps(webgpu={**GPU, "limits": {"max_storage_buffer_binding_size": 2**24}})
NO_BANDWIDTH = caps(bandwidth=None)
CAPPED_HINT = caps(bandwidth={"mbps": 10.0, "source": "network-information"})

# (rows, kwargs, mode, reason)
TABLE = [
    # Override.
    (10**8, dict(capabilities=WEBGPU, aggregation="client"), "client", "override"),
    (10, dict(capabilities=WEBGPU, aggregation="server"), "server", "override"),
    (10, dict(aggregation="server", server=False), "static", "override"),
    # Policy beats size, override and static export.
    (10, dict(capabilities=WEBGPU, client_rows_allowed=False), "server", "policy"),
    (10, dict(capabilities=WEBGPU, client_rows_allowed=False, aggregation="server"), "server", "policy"),
    (10, dict(client_rows_allowed=False, server=False), "static", "policy"),
    # Reduction support.
    (10, dict(capabilities=WEBGPU, reduction="std"), "server", "reduction"),
    (10, dict(capabilities=WEBGPU, reduction="first"), "server", "reduction"),
    (10, dict(capabilities=WEBGPU, geometry="lines"), "server", "reduction"),
    (10, dict(capabilities=WEBGPU, geometry="raster"), "server", "reduction"),
    (10, dict(capabilities=WEBGPU, reduction="count_cat", ncat=300), "server", "reduction"),
    (10, dict(capabilities=WEBGPU, reduction="count_cat", ncat=256), "client", "budget"),
    (10, dict(reduction="std", server=False), "static", "reduction"),
    # Budget per backend.
    (10**7, dict(capabilities=WEBGPU), "client", "budget"),
    (10**7 + 1, dict(capabilities=WEBGPU), "server", "budget"),
    (5 * 10**6, dict(capabilities=WASM), "client", "budget"),
    (5 * 10**6 + 1, dict(capabilities=WASM), "server", "budget"),
    (5 * 10**6, dict(capabilities=SOFTWARE_GPU), "client", "budget"),
    (2 * 10**6, dict(capabilities=CPU), "client", "budget"),
    (2 * 10**6 + 1, dict(capabilities=CPU), "server", "budget"),
    # Budget limited by bandwidth, memory and buffer limits.
    (10**6, dict(capabilities=SLOW), "server", "budget"),
    (5 * 10**5, dict(capabilities=SLOW), "client", "budget"),
    (5 * 10**6, dict(capabilities=SMALL_MEMORY), "server", "budget"),
    (5 * 10**6, dict(capabilities=SMALL_BINDING), "server", "budget"),
    (10**7, dict(capabilities=NO_BANDWIDTH), "client", "budget"),
    (10**7, dict(capabilities=CAPPED_HINT), "client", "budget"),
    # Before the capability report arrives.
    (10**6, dict(), "client", "no-capabilities"),
    (10**6 + 1, dict(), "server", "no-capabilities"),
    # Static export without a server.
    (5 * 10**6, dict(server=False), "client", "static-export"),
    (5 * 10**6 + 1, dict(server=False), "static", "static-export"),
    (0, dict(capabilities=CPU), "client", "budget"),
]


@pytest.mark.parametrize("rows, kwargs, mode, reason", TABLE)
def test_decision_table(rows, kwargs, mode, reason):
    decision = resolve(rows, **kwargs)
    assert (decision.mode, decision.reason) == (mode, reason), decision.detail
    assert decision.client == (mode == "client")
    assert decision.rows == rows


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(client_rows_allowed=False), "forbids"),
        (dict(reduction="std"), "no std reduction"),
        (dict(geometry="lines"), "points only"),
        (dict(reduction="count_cat", ncat=1000), "at most 256"),
    ],
)
def test_client_override_that_cannot_be_honoured_raises(kwargs, match):
    with pytest.raises(AggregationError, match=match):
        resolve(10, aggregation="client", capabilities=WEBGPU, **kwargs)


@pytest.mark.parametrize(
    "rows, kwargs",
    [(10, dict(aggregation="both")), (-1, {}), (np.int64(-1), {}), (1.5, {}), (True, {}), ("10", {})],
)
def test_invalid_arguments(rows, kwargs):
    with pytest.raises(ValueError):
        resolve(rows, **kwargs)


def test_numpy_row_count():
    decision = resolve(np.int64(10**7), capabilities=WEBGPU)
    assert (decision.mode, type(decision.rows)) == ("client", int)


def test_newer_report_counts_as_no_report():
    newer = ClientCapabilities.from_report({"version": 2, "webgpu": GPU})
    assert client_backend(newer) is None
    assert resolve(10**6 + 1, capabilities=newer).reason == "no-capabilities"


def test_backend():
    assert [client_backend(c) for c in (None, WEBGPU, WASM, SOFTWARE_GPU, CPU)] == [
        None,
        "webgpu",
        "wasm",
        "wasm",
        "cpu",
    ]


def test_budget_bytes_per_row():
    assert client_budget(WEBGPU, "count").transfer_bytes_per_row == 8
    assert client_budget(WEBGPU, "mean").transfer_bytes_per_row == 12
    assert client_budget(WEBGPU, "count_cat").transfer_bytes_per_row == 9
    assert client_budget(WEBGPU, "count_cat").resident_bytes_per_row == 12
    assert client_budget(WEBGPU, "mean", extra_bytes_per_row=8).transfer_bytes_per_row == 20
    assert resolve(100, reduction="mean", capabilities=WEBGPU).transfer_bytes == 1200


@pytest.mark.parametrize(
    "capabilities, reduction, limited_by, max_rows",
    [
        (WEBGPU, "count", "backend", 10**7),
        # 10 Mbps for 5 s is 6.25 MB: 781250 rows of x and y.
        (SLOW, "count", "transfer", 781_250),
        (SLOW, "mean", "transfer", 520_833),
        # A quarter GiB at half share, 8 bytes per row resident times 4 copies.
        (SMALL_MEMORY, "count", "memory", 2**27 // 32),
        (SMALL_BINDING, "count", "gpu-binding", 2**22),
        (None, "count", "unknown", DEFAULT_LIMITS.unknown_client_rows),
    ],
)
def test_budget_limits(capabilities, reduction, limited_by, max_rows):
    budget = client_budget(capabilities, reduction)
    assert (budget.limited_by, budget.max_rows) == (limited_by, max_rows)


def test_wasm_memory_limit():
    limits = dataclasses.replace(DEFAULT_LIMITS, wasm_rows=10**9, memory_fraction=100.0)
    budget = client_budget(caps(webgpu=None, bandwidth=None), "count_cat", limits=limits)
    assert budget.limited_by == "wasm-memory"
    assert budget.max_rows == 3 * 2**30 // 12


@pytest.mark.parametrize(
    "bandwidth, mbps",
    [
        (FAST, 1000.0),
        # A sample under 1 MiB, or of unknown size, counts at half its rate.
        ({"mbps": 1000.0, "bytes": 2**16, "source": "resource-timing"}, 500.0),
        ({"mbps": 1000.0, "source": "measured"}, 500.0),
        # The browser's hint is capped at 10 Mbps: at the cap it is no estimate, below it a slow link.
        ({"mbps": 10.0, "source": "network-information"}, None),
        ({"mbps": 2.5, "source": "network-information"}, 2.5),
        # Non-positive and non-finite rates are no estimate.
        ({"mbps": 0, "bytes": 2**24, "source": "measured"}, None),
        ({"mbps": -5, "bytes": 2**24, "source": "measured"}, None),
        ({"mbps": float("inf"), "bytes": 2**24, "source": "measured"}, None),
        (None, None),
    ],
)
def test_effective_bandwidth(bandwidth, mbps):
    assert effective_mbps(caps(bandwidth=bandwidth)) == mbps


def test_small_sample_lowers_the_budget():
    small = caps(bandwidth={"mbps": 100.0, "bytes": 2**16, "source": "resource-timing"})
    large = caps(bandwidth={"mbps": 100.0, "bytes": 2**24, "source": "measured"})
    assert client_budget(small).max_rows * 2 == client_budget(large).max_rows


def test_tuned_limits():
    limits = dataclasses.replace(DEFAULT_LIMITS, webgpu_rows=5 * 10**7)
    assert resolve(3 * 10**7, capabilities=WEBGPU).mode == "server"
    assert resolve(3 * 10**7, capabilities=WEBGPU, limits=limits).mode == "client"


def test_resolve_for_renderer():
    renderer = DatashaderRenderer(x="x", y="y", category="c", agg="count_cat", categories=[str(i) for i in range(300)])
    decision = resolve_for(renderer, 10)
    assert (decision.mode, decision.reason) == ("server", "reduction")

    renderer = DatashaderRenderer(x="x", y="y", values="v", agg="mean")
    assert resolve_for(renderer, 10**6 + 1).reason == "no-capabilities"
    renderer.set_from_json("capabilities", {"version": 1, "webgpu": GPU, "device_memory_gb": 8, "bandwidth": FAST})
    decision = resolve_for(renderer, 10**6 + 1)
    assert (decision.mode, decision.reason, decision.budget.backend) == ("client", "budget", "webgpu")
    assert decision.budget.transfer_bytes_per_row == 12


TAXI_HINT = {"mbps": 6.1, "source": "network-information"}


def test_network_hint_is_ignored_on_loopback():
    """The hint that limited the taxi preview to 317,708 rows says nothing about localhost."""
    remote = caps(bandwidth=TAXI_HINT, loopback=False)
    local = caps(bandwidth=TAXI_HINT, loopback=True)
    assert effective_mbps(remote) == 6.1 and client_budget(remote).limited_by == "transfer"
    assert effective_mbps(local) is None
    assert client_budget(local).limited_by != "transfer"
    assert ClientCapabilities.from_report({"version": 1}).loopback is None


def test_measured_throughput_wins_over_the_report():
    hint = caps(bandwidth=TAXI_HINT, loopback=False)
    # 1.3 MB aggregates arriving in 64 ms: about 160 Mbps.
    received = Bandwidth(mbps=162.5, source="received", bytes=8 * 2**20, ms=400.0)
    assert effective_mbps(hint, measured=received) == 162.5
    assert client_budget(hint, measured=received).max_rows > 10 * client_budget(hint).max_rows
    # It also replaces a faster estimate from the report: it is what this page actually got.
    assert effective_mbps(WEBGPU, measured=Bandwidth(mbps=50.0, source="received", bytes=2**24)) == 50.0
    # A small measurement counts at half its rate, and an unusable one falls back to the report.
    assert effective_mbps(WEBGPU, measured=Bandwidth(mbps=50.0, source="received", bytes=2**17)) == 25.0
    assert effective_mbps(WEBGPU, measured=Bandwidth(mbps=float("nan"), source="received")) == 1000.0
    assert resolve(10**6, capabilities=hint, measured=received).mode == "client"
    assert resolve(10**6, capabilities=hint).mode == "server"
