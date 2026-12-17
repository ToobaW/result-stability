"""Prepare a 3D scene for the check: 20,000 clearly visible splats with their position and colour.

    python get_data.py                 the carved tree trunk from Niantic's spz project
    python get_data.py my_scene.ply    your own 3D Gaussian splatting scene

A second name changes where the result goes: python get_data.py my_scene.ply my_folder/scene.ply
"""

import gzip
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/nianticlabs/spz/main/samples/racoonfamily.spz"
BASE = 0.28209479177387814  # turns the first colour coefficient of a splat into a colour
KINDS = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "uint": "<u4"}
here = Path(__file__).parent


def download():
    file = here / "racoonfamily.spz"
    if not file.exists():
        urllib.request.urlretrieve(URL, file)
    data = gzip.decompress(file.read_bytes())
    _, version, count, _, precision, _, _ = struct.unpack("<IIIBBBB", data[:16])
    assert version == 2, "this reader knows version 2 of the format"
    raw = np.frombuffer(data, np.uint8, 9 * count, 16).reshape(count, 3, 3).astype(np.int32)
    place = raw[..., 0] | raw[..., 1] << 8 | raw[..., 2] << 16
    place = np.where(place & 0x800000, place - (1 << 24), place) / (1 << precision)
    alpha = np.frombuffer(data, np.uint8, count, 16 + 9 * count) / 255
    colour = np.frombuffer(data, np.uint8, 3 * count, 16 + 10 * count).reshape(count, 3) / 255
    middle = np.median(place[alpha > 0.5], axis=0)
    trunk = (np.linalg.norm((place - middle)[:, [0, 2]], axis=1) < 1.3) & (np.abs(place[:, 1] - middle[1]) < 2.5)
    size = np.frombuffer(data, np.uint8, 3 * count, 16 + 13 * count).reshape(count, 3) / 16 - 10
    turn = np.frombuffer(data, np.uint8, 3 * count, 16 + 16 * count).reshape(count, 3) / 127.5 - 1
    turn = np.column_stack([np.sqrt(np.maximum(0, 1 - (turn**2).sum(axis=1))), turn])
    return place, (colour - 0.5) / 0.15 * BASE + 0.5, alpha * trunk, size, turn


def own(file):
    data = Path(file).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    lines = data[:end].decode("ascii").splitlines()
    count = next(int(line.split()[2]) for line in lines if line.startswith("element vertex"))
    kinds = np.dtype([(line.split()[2], KINDS[line.split()[1]]) for line in lines if line.startswith("property")])
    splats = np.frombuffer(data, kinds, count, end)
    pick = lambda *names: np.column_stack([splats[name] for name in names]).astype(float)
    colour = pick("f_dc_0", "f_dc_1", "f_dc_2") * BASE + 0.5 if "f_dc_0" in kinds.names else pick("red", "green", "blue") / 255
    alpha = 1 / (1 + np.exp(-splats["opacity"].astype(float))) if "opacity" in kinds.names else np.ones(count)
    place = pick("x", "y", "z")
    # Phone apps wrap a scan in a huge ball of sky. It is far from everything else, so leave it out.
    far = np.linalg.norm(place - np.median(place[alpha > 0.5], axis=0), axis=1)
    size = pick("scale_0", "scale_1", "scale_2") if "scale_0" in kinds.names else None
    turn = pick("rot_0", "rot_1", "rot_2", "rot_3") if "rot_0" in kinds.names else None
    return place, colour, alpha * (far < 10 * np.median(far[alpha > 0.5])), size, turn


def choose(alpha):
    """The splats that are checked: up to 20,000 of those that are clearly visible."""
    clear = np.flatnonzero(alpha > 0.5)
    return np.sort(np.random.default_rng(0).choice(clear, min(20000, len(clear)), replace=False))


if __name__ == "__main__":
    place, colour, alpha, _, _ = own(sys.argv[1]) if len(sys.argv) > 1 else download()
    pick = choose(alpha)
    names = ("x", "y", "z", "red", "green", "blue")
    points = np.hstack([place[pick], np.clip(colour[pick], 0, 1)]).astype("<f4")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}", *(f"property float {n}" for n in names), "end_header"]
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "scene.ply"
    target.write_bytes(("\n".join(header) + "\n").encode() + points.tobytes())
    print(f"{len(points)} of {len(place)} splats")
