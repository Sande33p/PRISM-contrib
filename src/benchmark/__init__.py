"""Benchmark selectors and reference-run records for the PR #21 comparison.

Submodules stay import-light: importing them must not import torch,
transformers or any backend adapter. Import the submodule you need directly,
for example ``src.benchmark.olmo_reference``.
"""
