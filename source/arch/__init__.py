"""HodgeMoE architecture.

The prediction path consists of a shared embedding, a controller, transformer experts, and a field decoder.

build_v57_gated_hodge_vef_model constructs the model from the training configuration."""

from .model import build_v57_gated_hodge_vef_model as build_model

# Export the model builder and component classes.
__all__ = ["build_model"]
