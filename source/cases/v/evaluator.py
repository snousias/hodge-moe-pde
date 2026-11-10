# ========================================================================================
# EVALUATORS, bf16   —   the precision the vertex-only metrics were measured in
# ========================================================================================
"""Evaluation with bf16 autocast for config_v.toml and VARIANT=v.

The model forward pass runs under torch.autocast(bfloat16). The shared field and lift
evaluators are called with a temporary model-builder wrapper. The original builders
are restored when evaluation ends. Checkpoint parameters remain in fp32."""
# __deployment_path_bootstrap__
import os as _o, sys as _s
_ROOT = _o.path.dirname(_o.path.abspath(__file__))
while _ROOT != _o.path.dirname(_ROOT) and not _o.path.isfile(
        _o.path.join(_ROOT, "variants.toml")):
    _ROOT = _o.path.dirname(_ROOT)                      # deployment root (holds variants.toml)
for _d in (_o.path.join(_ROOT, "source", "shared"), _o.path.join(_ROOT, "source"), _ROOT):
    if _d not in _s.path:
        _s.path.insert(0, _d)

import contextlib

import torch

__all__ = ["fields_main", "lift_main", "AutocastModel"]

DTYPE = torch.bfloat16


class AutocastModel(object):
    """Model proxy that applies autocast to the forward pass.

    Parameter access and state loading are delegated to the wrapped model.
    to(), eval(), and train() return this proxy."""

    def __init__(self, model, dtype=DTYPE):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_dtype", dtype)

    def __call__(self, *args, **kwargs):
        # Device read from the parameters, so this is correct whether the model was moved
        # before or after wrapping, and on CPU as well as CUDA.
        try:
            device_type = next(self._model.parameters()).device.type
        except StopIteration:
            device_type = "cpu"
        with torch.autocast(device_type, dtype=self._dtype):
            return self._model(*args, **kwargs)

    # keep the proxy in place across the fluent calls the evaluators make
    def to(self, *a, **k):
        self._model.to(*a, **k)
        return self

    def eval(self):
        self._model.eval()
        return self

    def train(self, mode=True):
        self._model.train(mode)
        return self

    def __getattr__(self, name):          # parameters(), load_state_dict(), analyzer, aux, ...
        return getattr(object.__getattribute__(self, "_model"), name)

    def __setattr__(self, name, value):
        setattr(self._model, name, value)

    def __repr__(self):
        return "AutocastModel(%s, dtype=%s)" % (type(self._model).__name__, self._dtype)


@contextlib.contextmanager
def _builder_patched(module, attr, dtype=DTYPE):
    """Make `module.attr(...)` return an autocast-wrapped model for the duration of the block."""
    original = getattr(module, attr)

    def build_wrapped(*a, **k):
        return AutocastModel(original(*a, **k), dtype=dtype)

    setattr(module, attr, build_wrapped)
    try:
        yield
    finally:
        setattr(module, attr, original)


def fields_main():
    """Field metrics (rel-L2, R2, Volume, Surf) with the forward in bf16."""
    from evaluation import fields
    print("[cases.v] bf16 autocast evaluation (forward pass only)", flush=True)
    with _builder_patched(fields, "build_model"):
        return fields.main()


def lift_main():
    """Mesh-native lift (C_L rel-L2, rho_L) with the forward in bf16."""
    from evaluation import lift
    print("[cases.v] bf16 autocast evaluation (forward pass only)", flush=True)
    with _builder_patched(lift, "build_mesh_opformer_model"):
        return lift.main()
