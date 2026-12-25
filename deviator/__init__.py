"""Deviator: learning how local geometry edits change a simulated response.

Subpackages:
    models   Deviator, the shared network every model is built on, and the literature
             baselines (Transolver, GeoTransolver, MeshGraphNet)
    data     the hood local-edit dataset and the B1/B3/B4 benchmark bundles
    metrics  HIC15 and the edit-effect scores

This file and ``data/__init__.py`` and ``metrics/__init__.py`` import nothing, so the
numpy-only modules (``deviator.data.abaqus``, ``deviator.metrics.hic``) also load in the
solver environment of ``data_generation/``, which has no torch. ``models/__init__.py``
imports the models (torch).
"""
