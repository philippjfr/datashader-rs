"""Small HoloViews elements shared by the server app and its reference images."""

import holoviews as hv
import numpy as np
import pandas as pd

KINDS = ["Path", "Contours", "Polygons", "Segments", "Spikes", "Graph"]


def element(kind):
    v = np.array([3.0, 1.0, 5.0])
    cat = pd.Categorical(["b", "a", "b"])
    x, y = np.array([0.3, 2.4, 3.1]), np.array([2.7, 0.6, 3.4])
    dims = ["weight", "grouping"]
    if kind == "Segments":
        return hv.Segments((x, y, x + 1, y + 1, v, cat), vdims=dims)
    if kind == "Spikes":
        return hv.Spikes(pd.DataFrame(dict(x=x, height=y, weight=v, grouping=cat)), vdims=["height", *dims])
    if kind == "Graph":
        return hv.Graph((([0, 1, 2], [1, 2, 0], v, cat), (x, y, [0, 1, 2])), vdims=dims)
    paths = [
        dict(x=[0.1, 3.2, 3.2, 0.1], y=[0.1, 0.1, 3.3, 3.3]),
        dict(x=[0.2, 3.4, 2.2], y=[0.2, 1.5, 2.6]),
        dict(x=[1.6, 3.8, 2.2], y=[2.5, 1.5, 3.6]),
    ]
    if kind == "Polygons":
        paths[0]["holes"] = [[[(0.6, 0.6), (0.6, 1.2), (1.1, 1.2), (1.1, 0.6)]]]
    for i, path in enumerate(paths):
        path.update(weight=v[i], grouping=cat[i])
    return getattr(hv, kind)(paths, vdims=dims)
