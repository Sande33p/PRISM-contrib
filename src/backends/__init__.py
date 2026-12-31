"""Dependency-free backend metadata; importing this package never loads a model.

Execution contracts live in ``src.backends.execution`` and adapters are built
through ``src.backends.factory``; neither is imported here.
"""

from .capabilities import (
    describe_backend,
    has_execution_factory,
    known_capabilities,
    list_backends,
    resolve_backend,
)
from .contracts import BackendDescriptor

__all__ = (
    "BackendDescriptor",
    "list_backends",
    "describe_backend",
    "resolve_backend",
    "known_capabilities",
    "has_execution_factory",
)
