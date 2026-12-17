"""Group cells by the genes they use, with the steps of the Scanpy tutorial for these cells."""

import argparse
import warnings

warnings.filterwarnings("ignore")
import scanpy as sc

args = argparse.ArgumentParser()
args.add_argument("input")
args.add_argument("output")
args.add_argument("--seed", type=int, default=0)
args.add_argument("--resolution", type=float, default=1.0, help="higher values give more, smaller groups")
args = args.parse_args()

cells = sc.read_h5ad(args.input)
sc.pp.pca(cells, svd_solver="arpack", random_state=args.seed)
sc.pp.neighbors(cells, n_neighbors=10, n_pcs=40, random_state=args.seed)
sc.tl.leiden(cells, resolution=args.resolution, random_state=args.seed, flavor="igraph", n_iterations=2, directed=False)
cells.obs["leiden"].rename("group").rename_axis("cell").to_csv(args.output)
