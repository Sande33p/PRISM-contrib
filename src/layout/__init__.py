"""Backend-independent conversation layout.

:mod:`src.layout.plan` holds the shared semantic slot plan that is built before
tokenization, and the validated v2 layout limits. Backend-specific compilers
consume a plan. Importing this package imports nothing; :mod:`src.layout.plan`
is pure Python and does not import torch.
"""
