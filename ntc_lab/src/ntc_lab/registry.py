"""Minimal name -> builder registry used for models and signals."""

from __future__ import annotations

from typing import Callable, Dict, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str) -> None:
        self.name = name
        self._items: Dict[str, Callable[..., T]] = {}

    def register(self, key: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(fn: Callable[..., T]) -> Callable[..., T]:
            if key in self._items:
                raise KeyError(f"{key!r} already registered in {self.name}")
            self._items[key] = fn
            return fn

        return deco

    def get(self, key: str) -> Callable[..., T]:
        if key not in self._items:
            raise KeyError(f"unknown {self.name} {key!r}; available: {self.keys()}")
        return self._items[key]

    def keys(self) -> list[str]:
        return sorted(self._items)
