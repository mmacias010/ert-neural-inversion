"""Supervised inversion networks on the synthetic dataset (``docs/group3_dataset_spec.md``).

``data``: shard loading, seed-based split, load-time noise, dataset-level normalization.
``coverage``: survey coverage mask. ``metrics``: per-sample metrics, masked and unmasked.
``formats``: network input formats. ``ersinvnet``: network A. ``train``: training and evaluation.
PyTorch is imported by ``formats``, ``ersinvnet`` and ``train`` only.
"""
