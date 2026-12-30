"""Shared multimodal frontend for adapter-built language backends.

The frontend turns encoder and projector outputs into backend-independent
observation records (:mod:`src.frontend.observation`). Importing this package
imports nothing; import the submodule you need. The submodules import torch
but never transformers or a scientific encoder dependency.
"""
