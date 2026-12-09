"""A labelled single-cell embedding: cluster names placed over the densest parts of each cluster.

`labels=True` adds a DatashaderLabels renderer that names the categories of the colour
dimension where they are dense in the current view; zoom in and the labels are laid out again
for what is visible. With `fine_labels` set to a finer column (subtypes), a cluster that fills
the view is labelled by its subtypes.

The data is a UMAP of the 4 million cells of Cao et al. 2020 (CELLxGENE) as NumPy files:
umap.npy (float32, N x 2), one <column>.npy of int16 codes per category column and
categories.json with the names. Pass their directory as the first argument or in
DSB_EMBEDDING; without one a synthetic embedding with subtypes is used.

    pixi run -e bokeh python examples/holoviews/labels.py [DIR]   # writes examples/holoviews/labels.html
    python -m http.server 8765 --directory examples/holoviews       # open http://localhost:8765/labels.html
"""

import json
import os
import sys
from pathlib import Path

import holoviews as hv
import numpy as np
import pandas as pd

from datashader_bokeh.holoviews import register

hv.extension("bokeh")
register()

HERE = Path(__file__).parent


def load_embedding(directory, columns=("Main_cluster_name",)):
    directory = Path(directory)
    xy = np.load(directory / "umap.npy")
    names = json.loads((directory / "categories.json").read_text())
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})
    for c in columns:
        df[c] = pd.Categorical.from_codes(np.load(directory / f"{c}.npy"), names[c])
    return df


def synthetic(n=2_000_000, seed=0):
    """Gaussian clusters of cell types, each made of two to four subtypes side by side."""
    rng = np.random.default_rng(seed)
    types = ["B cell", "T cell", "NK cell", "Monocyte", "Erythroid", "Neuron", "Hepatocyte", "Fibroblast"]
    centers = rng.uniform(-12, 12, (len(types), 2))
    nsub = rng.integers(2, 5, len(types))
    k = rng.integers(0, len(types), n)
    sub = rng.integers(0, 4, n) % nsub[k]
    angle = rng.uniform(0, np.pi, len(types))[k]
    offs = (sub - (nsub[k] - 1) / 2) * 1.4
    x = centers[k, 0] + offs * np.cos(angle) + rng.normal(0, 0.5, n)
    y = centers[k, 1] + offs * np.sin(angle) + rng.normal(0, 0.5, n)
    cell_type = np.array(types)[k]
    subtype = pd.Series(cell_type).str.cat(pd.Series(sub + 1).astype(str), sep=" ")
    return pd.DataFrame({"x": x, "y": y, "cell_type": pd.Categorical(cell_type), "subtype": pd.Categorical(subtype)})


def make_plot(directory=None):
    if directory is not None:
        df, color, fine = load_embedding(directory), "Main_cluster_name", None
    else:
        df, color, fine = synthetic(), "cell_type", "subtype"
    vdims = [color] + ([fine] if fine else [])
    return hv.Points(df, ["x", "y"], vdims).opts(
        color=color,
        cmap="glasbey_hv",
        labels=True,
        fine_labels=fine,
        label_options={"max_labels": 40},
        show_legend=False,
        tools=["hover", "box_select", "lasso_select"],
        active_tools=["wheel_zoom"],
        width=1000,
        height=750,
        xaxis=None,
        yaxis=None,
        title=f"{len(df):,} cells",
    )


if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DSB_EMBEDDING")
    hv.save(make_plot(directory), HERE / "labels.html", resources="inline")
    print(f"wrote {HERE / 'labels.html'}")
