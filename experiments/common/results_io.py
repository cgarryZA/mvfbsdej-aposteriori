"""Read and write the paper's result files."""

import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def read_json(path):
    """Read UTF-8 JSON, rejecting non-finite numbers and repeated keys."""
    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite number {token}")
        return value

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: repeated key {key!r}")
            result[key] = value
        return result

    with open(path, encoding="utf-8") as stream:
        return json.load(stream, parse_float=finite_float, parse_constant=finite_float,
                         object_pairs_hook=unique_object)


def _plain(value):
    """Convert NumPy scalars and require string keys throughout the result."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON object key must be a string: {key!r}")
            result[key] = _plain(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def write_json(path, obj, *, indent: int | None = 2):
    """Write UTF-8 JSON with finite numbers."""
    text = json.dumps(_plain(obj), indent=indent, allow_nan=False)
    write_text(path, text)


def finite_or_none(x):
    """Represent an undefined measurement as JSON null."""
    return x if x is not None and math.isfinite(x) else None


@contextmanager
def _staged_file(path):
    """Replace the destination after the temporary file has closed successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as stream:
            yield stream
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_text(path, text):
    with _staged_file(path) as stream:
        stream.write(text.encode("utf-8"))


def write_npz(path, arrays, *, compressed=False):
    save = np.savez_compressed if compressed else np.savez
    with _staged_file(path) as stream:
        save(stream, **arrays)
