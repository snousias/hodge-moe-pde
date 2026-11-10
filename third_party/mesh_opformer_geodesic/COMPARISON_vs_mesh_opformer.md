# Package components

`mesh_opformer_geodesic` imports mesh and neighbourhood utilities from `mesh_opformer`
and `mesh_sim`.

| Module | Contents |
|---|---|
| `neighborhoods.py` | Graph-hop rings and per-ring sampling quotas |
| `layers/ring_attention.py` | Additive attention bias indexed by head and ring |
| `geodesic_metric.py` | Shortest-path distances using Euclidean edge lengths |
| `laplacian.py` | Length-weighted incidence matrices |

## Neighbour lists

Vertex and edge neighbor lists are initially generated from graph-hop rings.
Neighbour lists are computed once for each mesh and reused during training and evaluation.

The HodgeMoE configuration uses a maximum of eight graph steps, 256 stored entries for
vertices and edges, and a ring-quota decay of 0.55. The controller uses the list lengths
specified in `config.toml` and `config_v.toml`.

## Attention bias

`RingBias` stores one scalar per head and ring. `ring_sparse_attention` adds these values
to the attention logits. The parameters are initialized to zero.

## Distance-based neighbourhoods

`extract_metric_ring_neighborhoods` computes shortest paths using edge lengths and groups
neighbours into distance bands. `length_weighted_incidence` applies inverse edge lengths to the
signed incidence entries. These are optional package functions.

## HodgeMoE configuration

The released configurations use hop-ring neighbour extraction. The controller uses
Gaussian star operators implemented in `source/arch/psd_hodge.py`.
