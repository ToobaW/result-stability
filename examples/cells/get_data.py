"""Download the 2,638 blood cells of the Scanpy tutorial (from 10x Genomics) and keep what the analysis needs."""

import urllib.request
from pathlib import Path

import anndata

URL = "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad"
here = Path(__file__).parent
full = here / "pbmc3k.h5ad"
if not full.exists():
    urllib.request.urlretrieve(URL, full)
data = anndata.read_h5ad(full)
anndata.AnnData(data.X, obs=data.obs[[]], var=data.var[[]]).write_h5ad(here / "cells.h5ad")
known = data.obs["louvain"].astype(str)
lines = [f"{cell},{kind},{x:.3f},{y:.3f}" for cell, kind, (x, y) in zip(data.obs_names, known, data.obsm["X_umap"])]
(here / "known_types.csv").write_text("cell,type,x,y\n" + "\n".join(lines) + "\n")
print(f"{data.n_obs} cells, {data.n_vars} genes")
