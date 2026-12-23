from __future__ import annotations

import functools
from types import (
    BuiltinFunctionType,
    ClassMethodDescriptorType,
    FunctionType,
    MethodDescriptorType,
    MethodType,
    MethodWrapperType,
    WrapperDescriptorType,
)

from pyrover.version import VERSION_STR

__all__ = ["describe"]

_FUNCTION_TYPES = (
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    MethodWrapperType,
    MethodDescriptorType,
    WrapperDescriptorType,
    ClassMethodDescriptorType,
    type,
)


def describe(engine) -> dict:
    """The class, the version of pyrover and the public settings of an engine, ready for `json.dumps`."""
    return {"class": _class_name(engine), "version": VERSION_STR, "settings": _settings(engine, (id(engine),))}


def _class_name(obj) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _function_name(func) -> str:
    return f"{getattr(func, '__module__', None) or 'builtins'}.{func.__qualname__}"


def _fields(obj) -> dict | None:
    """The public attributes of an object, from `__dict__` and `__slots__`; None when it has neither."""
    names = [name for cls in type(obj).__mro__ for name in cls.__dict__.get("__slots__", ())]
    if not names and not hasattr(obj, "__dict__"):
        return None
    fields = dict(getattr(obj, "__dict__", {}))
    fields.update((name, getattr(obj, name)) for name in names if hasattr(obj, name))
    return {name: value for name, value in fields.items() if not name.startswith("_")}


def _settings(obj, path: tuple[int, ...]) -> dict:
    return {name: _convert(value, path) for name, value in sorted(_fields(obj).items())}


def _convert(value, path: tuple[int, ...]):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_convert(v, path) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_convert(v, path) for v in value), key=repr)  # a set has no fixed order
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _convert(v, path) for k, v in value.items()}
    if isinstance(value, _FUNCTION_TYPES):
        return _function_name(value)
    if isinstance(value, functools.partial):
        return {
            "function": _convert(value.func, path),
            "args": [_convert(v, path) for v in value.args],
            "keywords": {k: _convert(v, path) for k, v in sorted(value.keywords.items())},
        }
    if _fields(value) is not None:
        if id(value) in path:
            return _class_name(value)
        return {"class": _class_name(value), "settings": _settings(value, path + (id(value),))}
    return repr(value)
