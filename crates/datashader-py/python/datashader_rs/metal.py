"""Removed: use `datashader_rs.gpu`, which runs on Metal through wgpu on macOS."""

raise ImportError(
    "datashader_rs.metal has been removed. Use datashader_rs.gpu instead: it runs on Metal "
    "through wgpu on macOS (Points replaces GpuPoints; see docs/notes/metal-vs-wgpu.md)."
)
