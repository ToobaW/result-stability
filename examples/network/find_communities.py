"""Find communities in a network: groups of organisations that link to each other more than to the rest."""

import argparse
import csv
import random

import igraph

args = argparse.ArgumentParser()
args.add_argument("input")
args.add_argument("output")
args.add_argument("--seed", type=int, default=0)
args.add_argument("--resolution", type=float, default=1.0, help="higher values give more, smaller communities")
args.add_argument("--method", choices=["leiden", "louvain"], default="leiden")
args = args.parse_args()

igraph.set_random_number_generator(random.Random(args.seed))
with open(args.input, encoding="utf-8") as file:
    network = igraph.Graph.TupleList(((r["source"], r["target"]) for r in csv.DictReader(file)), directed=False)
network.simplify()
if args.method == "leiden":
    found = network.community_leiden(objective_function="modularity", n_iterations=2, resolution=args.resolution)
else:
    found = network.community_multilevel()
with open(args.output, "w", encoding="utf-8") as out:
    out.write("organisation,community\n")
    out.writelines(f"{name},{group}\n" for name, group in zip(network.vs["name"], found.membership))
