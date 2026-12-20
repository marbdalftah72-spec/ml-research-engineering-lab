"""Model serialization: JSON metadata + .npz array store, with versioning.

Layout for ``save_model(model, "path/to/model")``::

    path/to/model.json   metadata, hyper-parameters, scalar params, tree
    path/to/model.npz    every NumPy array found in the parameter tree

A path ending in ``.json``/``.npz`` is treated as the stem.  Parameter
extraction prefers ``state_dict()``, then ``get_params()`` merged with
fitted ``__dict__`` entries ending in ``_``, then plain ``__dict__``.
Only JSON-safe scalars/strings/lists/dicts and NumPy arrays are stored —
no pickle, so artifacts are safe to load from untrusted sources.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

__all__ = [
    "save_model", "load_model", "save_params", "load_params",
    "save_checkpoint", "load_checkpoint", "ModelArtifact",
    "FORMAT_VERSION", "SerializationError",
]

FORMAT_VERSION = "1.0"
MLFW_VERSION = "0.1.0"


class SerializationError(ValueError):
    pass


@dataclass
class ModelArtifact:
    """Result of load_model() when no model_class is supplied."""
    params: dict
    metadata: dict = field(default_factory=dict)

    @property
    def class_name(self):
        return self.metadata.get("class_name")


def _stem(path) -> str:
    path = os.fspath(path)
    for ext in (".json", ".npz"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def _encode(obj, arrays: dict, prefix="p"):
    """JSON-safe encoding; arrays are hoisted into ``arrays``."""
    if isinstance(obj, np.ndarray):
        key = f"{prefix}_{len(arrays)}"
        arrays[key] = obj
        return {"__array__": key, "dtype": str(obj.dtype),
                "shape": list(obj.shape)}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _encode(v, arrays, prefix) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return {"__tuple__": isinstance(obj, tuple),
                "items": [_encode(v, arrays, prefix) for v in obj]}
    raise SerializationError(
        f"cannot serialize value of type {type(obj).__name__}: {obj!r}")


def _decode(obj, arrays):
    if isinstance(obj, dict):
        if "__array__" in obj:
            key = obj["__array__"]
            if key not in arrays:
                raise SerializationError(f"missing array {key!r} in .npz store")
            return arrays[key]
        if "__tuple__" in obj:
            items = [_decode(v, arrays) for v in obj["items"]]
            return tuple(items) if obj["__tuple__"] else items
        return {k: _decode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v, arrays) for v in obj]
    return obj


def _extract_params(model) -> dict:
    if isinstance(model, dict):
        return dict(model)
    if callable(getattr(model, "state_dict", None)):
        return dict(model.state_dict())
    params: dict[str, Any] = {}
    if callable(getattr(model, "get_params", None)):
        params.update(model.get_params())
    for key, value in vars(model).items():
        if key.startswith("_") and not key.endswith("_"):
            continue
        if callable(value):
            continue
        params.setdefault(key, value)
    return params


def _check_version(meta: dict):
    version = str(meta.get("format_version", ""))
    major = version.split(".")[0]
    if major != FORMAT_VERSION.split(".")[0]:
        raise SerializationError(
            f"unsupported format_version {version!r} (expected {FORMAT_VERSION})")


def save_params(params: dict, path, metadata: Optional[dict] = None) -> str:
    """Save a raw parameter dict; returns the JSON path written."""
    stem = _stem(path)
    parent = os.path.dirname(os.path.abspath(stem))
    os.makedirs(parent, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    tree = _encode(dict(params), arrays)
    meta = {
        "format_version": FORMAT_VERSION,
        "mlfw_version": MLFW_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **(metadata or {}),
    }
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "params": tree}, fh, indent=2)
    if arrays:
        np.savez(stem + ".npz", **arrays)
    elif os.path.exists(stem + ".npz"):
        os.remove(stem + ".npz")  # avoid stale arrays from an earlier save
    return stem + ".json"


def load_params(path):
    """Return ``(params, metadata)``."""
    stem = _stem(path)
    json_path = stem + ".json"
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"no model metadata at {json_path}")
    with open(json_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    meta = payload.get("metadata", {})
    _check_version(meta)
    arrays = {}
    if os.path.exists(stem + ".npz"):
        with np.load(stem + ".npz", allow_pickle=False) as store:
            arrays = {k: store[k] for k in store.files}
    return _decode(payload.get("params", {}), arrays), meta


def save_model(model, path, metadata: Optional[dict] = None) -> str:
    meta = {
        "class_name": type(model).__name__,
        "module": type(model).__module__,
        **(metadata or {}),
    }
    return save_params(_extract_params(model), path, metadata=meta)


def load_model(path, model_class=None):
    """Load a model.

    With ``model_class``: instantiate it (no-arg if possible, else via
    ``__new__``) and restore state via ``load_state_dict`` / ``set_params``
    / attribute assignment.  Without: return a :class:`ModelArtifact`.
    """
    params, meta = load_params(path)
    if model_class is None:
        return ModelArtifact(params=params, metadata=meta)
    try:
        model = model_class()
    except TypeError:
        model = model_class.__new__(model_class)
    if callable(getattr(model, "load_state_dict", None)):
        model.load_state_dict(params)
        return model
    remaining = dict(params)
    if callable(getattr(model, "set_params", None)):
        import inspect
        sig = inspect.signature(model_class.__init__)
        init_keys = [k for k in remaining if k in sig.parameters]
        if init_keys:
            model.set_params(**{k: remaining.pop(k) for k in init_keys})
    for key, value in remaining.items():
        setattr(model, key, value)
    return model


def save_checkpoint(path, model=None, epoch=None, history=None,
                    optimizer_state=None, extra: Optional[dict] = None) -> str:
    """Checkpoint for resumable training (model + epoch + history + ...)."""
    payload: dict[str, Any] = {"epoch": epoch, "history": history or {},
                               "extra": extra or {}}
    if model is not None:
        payload["model_params"] = _extract_params(model)
        payload["class_name"] = type(model).__name__
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    return save_params(payload, path, metadata={"kind": "checkpoint"})


def load_checkpoint(path, model=None, model_class=None) -> dict:
    """Return checkpoint dict; restores into ``model`` if given."""
    payload, meta = load_params(path)
    if meta.get("kind") != "checkpoint":
        raise SerializationError("file is not a checkpoint")
    if model is not None and "model_params" in payload:
        params = payload["model_params"]
        if callable(getattr(model, "load_state_dict", None)):
            model.load_state_dict(params)
        else:
            for k, v in params.items():
                setattr(model, k, v)
    elif model_class is not None and "model_params" in payload:
        model = model_class.__new__(model_class)
        for k, v in payload["model_params"].items():
            setattr(model, k, v)
        payload["model"] = model
    return payload
