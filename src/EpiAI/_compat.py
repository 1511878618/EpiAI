"""Compatibility for saved predictors and public names used before the naming cleanup."""

from __future__ import annotations

import importlib
import inspect
import sys
from functools import wraps
from importlib.machinery import ModuleSpec
from types import ModuleType


def legacy_keywords(**names):
    """Keep the original call signature while accepting snake_case keywords too."""

    def decorate(func):
        signature = inspect.signature(func)
        previous = {current: old for old, current in names.items()}
        if not previous.keys() <= signature.parameters.keys():
            raise ValueError(f"Invalid keyword alias for {func.__qualname__}")

        @wraps(func)
        def dispatch(*args, **kwargs):
            if kwargs:
                for old, new in names.items():
                    if old not in kwargs:
                        continue
                    if new in kwargs:
                        raise TypeError(f"{func.__name__} received both {old!r} and {new!r}")
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        # Clients use these names to discover optional exogenous inputs.
        dispatch.__signature__ = signature.replace(
            parameters=[
                param.replace(name=previous.get(param.name, param.name))
                for param in signature.parameters.values()
            ]
        )
        dispatch.__annotations__ = {
            previous.get(key, key): value for key, value in func.__annotations__.items()
        }
        return dispatch

    return decorate


def legacy_methods(**names):
    """Retain entry points used by older notebooks without duplicating the logic."""

    def decorate(cls):
        for old, new in names.items():
            setattr(cls, old, getattr(cls, new))
        return cls

    return decorate


def _lazy_alias(name, target):
    """Load layer dependencies only when the legacy import is actually used."""
    module = ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    module.__spec__ = ModuleSpec(name, loader=None)

    def resolve(attr):
        # inspect.getmodule probes every module in sys.modules for __file__.
        # Metadata lookups must not import unrelated optional backends.
        if attr.startswith("__") and attr != "__all__":
            raise AttributeError(attr)
        current = importlib.import_module(target)
        if attr == "__all__" and not hasattr(current, attr):
            return [key for key in vars(current) if not key.startswith("_")]
        return getattr(current, attr)

    module.__getattr__ = resolve
    module.__dir__ = lambda: dir(importlib.import_module(target))
    return module


def legacy_modules(package, aliases):
    """Keep pickle imports working without loading optional tensor libraries eagerly."""
    parent = sys.modules[package]
    for old, new in aliases.items():
        target = f"{package}.{new}"
        name = f"{package}.{old}"
        module = sys.modules.get(target)
        if module is None:
            module = _lazy_alias(name, target)
        sys.modules[name] = module
        setattr(parent, old, module)
