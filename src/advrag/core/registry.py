"""Name-based component registries.

Implementations register themselves under a short name::

    @CHUNKERS.register("recursive")
    class RecursiveChunker: ...

and the pipeline builds them from config::

    chunker = CHUNKERS.create(cfg.chunker.name, **cfg.chunker.params)

This keeps the choice of implementation out of the code and in the experiment config.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from advrag.core.errors import RegistryError

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[F], F]:
        """Decorator registering a class or factory function under ``name``."""

        def decorator(factory: F) -> F:
            if name in self._factories:
                raise RegistryError(f"{self.kind} '{name}' is already registered")
            self._factories[name] = factory
            return factory

        return decorator

    def create(self, name: str, **kwargs: Any) -> T:
        try:
            factory = self._factories[name]
        except KeyError:
            known = ", ".join(sorted(self._factories)) or "<none>"
            raise RegistryError(f"Unknown {self.kind} '{name}'. Registered: {known}") from None
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories


# One registry per swappable component type. Implementations are added in later phases.
PARSERS: Registry[Any] = Registry("parser")
CHUNKERS: Registry[Any] = Registry("chunker")
EMBEDDERS: Registry[Any] = Registry("embedder")
VECTOR_STORES: Registry[Any] = Registry("vector_store")
RETRIEVERS: Registry[Any] = Registry("retriever")
RERANKERS: Registry[Any] = Registry("reranker")
LLM_CLIENTS: Registry[Any] = Registry("llm_client")
