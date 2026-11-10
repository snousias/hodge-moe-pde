# mesh_opformer_geodesic

## Neighbour-list construction

Neighbour lists are computed once for each mesh and reused during training and evaluation.
Vertex and edge neighbor lists are initially generated from graph-hop rings.

`extract_geodesic_ring_neighborhoods` returns neighbour indices (`*_idx`) and hop distances
(`*_ring`). Indices use `-1` padding. The `max_hops`, `decay`, and list-length parameters
specify the graph search and sampling quotas.

`RingBias` and `ring_sparse_attention` provide a learned additive attention bias indexed by
head and ring. The bias is initialized to zero.

`extract_metric_ring_neighborhoods` uses edge lengths and distance bands.
`length_weighted_incidence` constructs length-weighted incidence matrices.

## Installation

Run from the repository root

```bash
pip install -e third_party/mesh_opformer_geodesic
python -m pytest third_party/mesh_opformer_geodesic/tests -q
```

## Neighbour extraction

```python
from mesh_opformer_geodesic import extract_geodesic_ring_neighborhoods

nb = extract_geodesic_ring_neighborhoods(
    {"d_0": d_0_scipy, "d_1": d_1_scipy},
    v_max=256, e_max=256, max_hops=8, seed=0, modes=("v", "e"),
)
geo["v_idx"], geo["v_ring"] = nb["v_idx"], nb["v_ring"]
```

The HodgeMoE dataset uses the hop-ring extractor for vertex and edge neighbour lists.
See [Package components](COMPARISON_vs_mesh_opformer.md).
