"""Split a 3D Gaussian splatting scene into parts: neighbouring splats of similar colour belong together."""

import argparse
import random

import igraph
import numpy as np
from scipy.spatial import cKDTree

args = argparse.ArgumentParser()
args.add_argument("input")
args.add_argument("output")
args.add_argument("--seed", type=int, default=0)
args.add_argument("--neighbours", type=int, default=12)
args.add_argument("--resolution", type=float, default=1.0, help="higher values give more, smaller parts")
args.add_argument("--colour", type=float, default=1.0, help="weight of colour against position")
args = args.parse_args()

data = open(args.input, "rb").read()
start = data.index(b"end_header\n") + len(b"end_header\n")
splats = np.frombuffer(data, "<f4", offset=start).reshape(-1, 6)
place, colour = splats[:, :3], splats[:, 3:]
size = np.sqrt(((place - place.mean(0)) ** 2).sum(1).mean())
features = np.hstack([(place - place.mean(0)) / size, args.colour * colour])

distance, neighbour = cKDTree(features).query(features, k=args.neighbours + 1)
distance, neighbour = distance[:, 1:], neighbour[:, 1:]
start = np.repeat(np.arange(len(features)), args.neighbours)
weight = np.exp(-((distance / np.median(distance)) ** 2)).ravel()

igraph.set_random_number_generator(random.Random(args.seed))
graph = igraph.Graph(len(features), np.column_stack([start, neighbour.ravel()]), edge_attrs={"weight": weight})
graph.simplify(combine_edges="max")
found = graph.community_leiden(objective_function="modularity", weights="weight", n_iterations=2,
                               resolution=args.resolution)
np.save(args.output, np.array(found.membership, dtype=np.int32))
print(len(found), "parts")
