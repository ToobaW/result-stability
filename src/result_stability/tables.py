"""Read an input file, change it in one controlled way, and write it back.

Every change returns a new table and never touches the original file.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu


class TableError(Exception):
    """The input file cannot be read or changed as asked."""


class TextTable:
    """A CSV or TSV file. Cells stay text, so unchanged cells are written back exactly."""

    def __init__(self, header, body, delimiter):
        self.header, self.body, self.delimiter = header, body, delimiter

    @classmethod
    def read(cls, path):
        text = Path(path).read_text(encoding="utf-8-sig")
        first = text.split("\n", 1)[0]
        delimiter = max(",\t;", key=first.count)
        rows = [row for row in csv.reader(io.StringIO(text), delimiter=delimiter) if row]
        if len(rows) < 3:
            raise TableError(f"{Path(path).name} needs a header and at least two rows.")
        if any(len(row) != len(rows[0]) for row in rows):
            raise TableError(f"{Path(path).name} has rows of different lengths.")
        return cls(rows[0], rows[1:], delimiter)

    def __len__(self):
        return len(self.body)

    def column(self, name):
        if name not in self.header:
            raise TableError(f'There is no column "{name}". Columns: {", ".join(self.header)}.')
        return self.header.index(name)

    def take(self, order):
        return TextTable(self.header, [self.body[i] for i in order], self.delimiter)

    def mix_columns(self, rng):
        if len(self.header) < 2:
            return None
        order = rng.permutation(len(self.header))
        return TextTable([self.header[i] for i in order],
                         [[row[i] for i in order] for row in self.body], self.delimiter)

    def rename(self, columns, rng):
        """Give every name in these columns a new one. Also returns new name -> old name."""
        places = [self.column(c) for c in columns]
        old = sorted({row[i] for row in self.body for i in places if row[i] != ""})
        codes = rng.choice(10**7, size=len(old), replace=False)
        word = "" if all(name.isdigit() for name in old) else "n"  # numbers stay numbers
        new = {name: f"{word}{code}" for name, code in zip(old, codes)}
        body = [list(row) for row in self.body]
        for row in body:
            for i in places:
                row[i] = new.get(row[i], row[i])
        return TextTable(self.header, body, self.delimiter), {v: k for k, v in new.items()}

    def nudge(self, size, rng, skip=()):
        """Change measured numbers in about the last digit that matters."""
        body = [list(row) for row in self.body]
        touched = False
        for i, name in enumerate(self.header):
            if name in skip:
                continue
            cells = [row[i] for row in body]
            try:
                values = [float(c) if c.strip() else None for c in cells]
            except ValueError:
                continue
            if all(v is None or v == int(v) for v in values if v is None or np.isfinite(v)):
                continue  # counts and codes are exact, so they are left alone
            touched = True
            for row, value, noise in zip(body, values, rng.standard_normal(len(body))):
                if value is not None and np.isfinite(value) and not row[i].strip().lstrip("-").isdigit():
                    row[i] = repr(float(value * (1 + size * noise)))
        return TextTable(self.header, body, self.delimiter) if touched else None

    def shuffle(self, column, unit, rng):
        """Deal the outcome out again at random, per row or per unit (such as a patient)."""
        at = self.column(column)
        body = [list(row) for row in self.body]
        if unit is None:
            values = [row[at] for row in body]
            for row, i in zip(body, rng.permutation(len(body))):
                row[at] = values[i]
        else:
            key, outcome = self.column(unit), {}
            for row in body:
                if outcome.setdefault(row[key], row[at]) != row[at]:
                    raise TableError(f'"{column}" is not the same in every row of {unit} {row[key]}.')
            units = list(outcome)
            dealt = dict(zip(units, (outcome[units[i]] for i in rng.permutation(len(units)))))
            for row in body:
                row[at] = dealt[row[key]]
        return TextTable(self.header, body, self.delimiter)

    def plant(self, column, unit, measure, size, rng):
        """Shuffle the outcome, then raise the measure in one of its two halves by `size` spreads.

        Also returns the p-value of a plain rank test on the same data, as a yardstick: with few
        rows no analysis can find the difference, and that is not the fault of the code.
        """
        table = self.shuffle(column, unit, rng)
        at, where = self.column(column), self.column(measure)
        sides = sorted({row[at] for row in table.body if row[at] != ""})
        if len(sides) != 2:
            raise TableError(f'"{column}" needs exactly two values to plant a difference, not {len(sides)}.')
        values = np.array([float(row[where]) if row[where].strip() not in {"", "NA", "NaN", "nan"} else np.nan for row in table.body])
        low, high = np.nanpercentile(values, [25, 75])
        spread = (high - low) / 1.349  # like a standard deviation, but codes such as -999 do not inflate it
        if not spread > 0:
            raise TableError(f'"{measure}" does not vary enough to plant a difference.')
        up, groups = size * spread, {side: {} for side in sides}
        far = np.abs(values - np.nanmedian(values)) > 10 * spread  # likely a code for "missing": leave it alone
        for n, (row, value) in enumerate(zip(table.body, values)):
            if np.isfinite(value) and not far[n] and row[at] in groups:
                value += up * (row[at] == sides[1])
                row[where] = repr(float(value))
                groups[row[at]].setdefault(row[self.column(unit)] if unit else n, []).append(value)
        plain = mannwhitneyu(*([np.mean(v) for v in groups[side].values()] for side in sides)).pvalue
        return table, float(plain)

    def write(self, path):
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=self.delimiter, lineterminator="\n")
            writer.writerow(self.header)
            writer.writerows(self.body)


class PlyTable:
    """A binary PLY file of points, such as a 3D Gaussian splatting scene."""

    TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
             "int": "<i4", "int32": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}

    def __init__(self, header, body):
        self.header, self.body = header, body

    @classmethod
    def read(cls, path):
        data = Path(path).read_bytes()
        end = data.find(b"end_header\n")
        if not data.startswith(b"ply") or end < 0:
            raise TableError(f"{Path(path).name} is not a PLY file.")
        lines = data[:end].decode("ascii").splitlines()
        elements = [line.split() for line in lines if line.startswith("element")]
        if "format binary_little_endian 1.0" not in lines or len(elements) != 1:
            raise TableError("Only binary PLY files that hold points and nothing else are supported.")
        kinds = [line.split()[1:] for line in lines if line.startswith("property")]
        dtype = np.dtype([(name, cls.TYPES[kind]) for kind, name in kinds])
        body = np.frombuffer(data, dtype, int(elements[0][2]), end + len(b"end_header\n"))
        return cls(lines, body)

    def __len__(self):
        return len(self.body)

    def take(self, order):
        return PlyTable(self.header, self.body[np.asarray(order)])

    def mix_columns(self, rng):
        return None

    def rename(self, columns, rng):
        raise TableError("Points in a PLY file have no names to change.")

    def nudge(self, size, rng, skip=()):
        body = self.body.copy()
        for name in body.dtype.names:
            if body.dtype[name].kind == "f" and name not in skip:
                body[name] *= (1 + size * rng.standard_normal(len(body))).astype(body.dtype[name])
        return PlyTable(self.header, body)

    def shuffle(self, column, unit, rng):
        if column not in self.body.dtype.names or unit is not None:
            raise TableError(f'The PLY file has no property "{column}" to shuffle.')
        body = self.body.copy()
        body[column] = body[column][rng.permutation(len(body))]
        return PlyTable(self.header, body)

    def write(self, path):
        lines = [f"element vertex {len(self.body)}" if line.startswith("element") else line
                 for line in self.header]
        Path(path).write_bytes(("\n".join(lines) + "\nend_header\n").encode("ascii") + self.body.tobytes())


class CellTable:
    """An AnnData file (.h5ad), the usual format for single-cell data. Rows are cells."""

    def __init__(self, data):
        self.data = data

    @classmethod
    def read(cls, path):
        try:
            import anndata
        except ImportError:
            raise TableError("Install anndata to read .h5ad files: pip install anndata") from None
        return cls(anndata.read_h5ad(path))

    def __len__(self):
        return self.data.n_obs

    def take(self, order):
        return CellTable(self.data[np.asarray(order)].copy())

    def mix_columns(self, rng):
        return CellTable(self.data[:, rng.permutation(self.data.n_vars)].copy())

    def rename(self, columns, rng):
        data, names = self.data.copy(), list(self.data.obs_names)
        codes = rng.choice(10**7, size=len(names), replace=False)
        data.obs_names = [f"n{code:07d}" for code in codes]
        return CellTable(data), dict(zip(data.obs_names, names))

    def nudge(self, size, rng, skip=()):
        data = self.data.copy()
        values = data.X.data if hasattr(data.X, "indptr") else data.X
        if np.all(values == np.round(values)):
            return None
        values *= (1 + size * rng.standard_normal(values.shape)).astype(values.dtype)
        return CellTable(data)

    def shuffle(self, column, unit, rng):
        data = self.data.copy()
        if unit is None:
            data.obs[column] = data.obs[column].to_numpy()[rng.permutation(data.n_obs)]
        else:
            first = data.obs.groupby(unit, observed=True)[column].agg(["first", "nunique"])
            if (first["nunique"] > 1).any():
                raise TableError(f'"{column}" is not the same in every row of one {unit}.')
            dealt = dict(zip(first.index, first["first"].to_numpy()[rng.permutation(len(first))]))
            data.obs[column] = data.obs[unit].map(dealt).to_numpy()
        return CellTable(data)

    def write(self, path):
        self.data.write_h5ad(path)


def read_table(path):
    kind = {".ply": PlyTable, ".h5ad": CellTable}.get(Path(path).suffix.lower(), TextTable)
    return kind.read(path)
