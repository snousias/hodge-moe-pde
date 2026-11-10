"""Training and evaluation entry points for the V and VEF configurations.

V uses bf16 autocast. VEF uses fp32. Both use the shared architecture, data, loss, and evaluation modules.
variants.toml maps each configuration to its checkpoint and entry points."""
import os as _o
import os

# Deployment root the directory holding variants.toml, located by walking up.
_ROOT = _o.path.dirname(_o.path.abspath(__file__))
while _ROOT != _o.path.dirname(_ROOT) and not _o.path.isfile(
        _o.path.join(_ROOT, "variants.toml")):
    _ROOT = _o.path.dirname(_ROOT)


def select(argv=None, default=None):
    """Return the case package selected by --variant or VARIANT.

    An absent variant uses the registry default. Import failures use the supplied default or vef."""
    import importlib
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    name = None
    for i, a in enumerate(argv):
        if a == "--variant" and i + 1 < len(argv):
            name = argv[i + 1]
        elif a.startswith("--variant="):
            name = a.split("=", 1)[1]
    if name is None:
        name = os.environ.get("VARIANT") or None
    if name is None:
        try:
            from variants import load_registry
            name = load_registry(_ROOT)[1]
        except Exception:
            name = default or "vef"
    try:
        from variants import resolve_variant
        name = resolve_variant(name, _ROOT, require_checkpoint=False)["name"]
    except Exception:
        pass
    try:
        return importlib.import_module("cases.%s" % name)
    except ImportError:
        return importlib.import_module("cases.%s" % (default or "vef"))


def evaluator(argv=None):
    """The case's evaluator module bf16 for v, the released fp32 code for vef."""
    import importlib
    pkg = select(argv)
    return importlib.import_module(pkg.__name__ + ".evaluator")
