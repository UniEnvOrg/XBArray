from __future__ import annotations

from typing import Generic, Optional, Protocol, Tuple, TypedDict, TypeVar, Union
from typing_extensions import NamedTuple
from dataclasses import dataclass
from abc import abstractmethod

__all__ = [
    "SupportsBufferProtocol",
    "DefaultDataTypes",
    "DataTypes",
    "Capabilities",
    "finfo_object",
    "iinfo_object",
    "NestedSequence",
    "EigenResult",
    "QRResult",
    "SlogdetResult",
    "SVDResult",
    "UniqueAllResult",
    "UniqueCountsResult",
    "UniqueInverseResult",
    "Info"
]

SupportsBufferProtocol = TypeVar("SupportsBufferProtocol")

"""
https://github.com/data-apis/array-api/blob/main/src/array_api_stubs/_2025_12/_types.py#L55
"""
_D = TypeVar("_D")
_Device = TypeVar("_Device")

# Inspection returns dictionaries of dtype values. Key names may vary with
# backend capabilities (e.g. extra dtypes, or x64 disabled), so retain the
# concrete value type without requiring a closed set of string keys.
DefaultDataTypes = dict[str, _D]
DataTypes = dict[str, _D]

Capabilities = TypedDict(
    "Capabilities",
    {
        "boolean indexing": bool,
        "data-dependent shapes": bool,
        "max dimensions": Optional[int],
    },
)

@dataclass
class finfo_object(Generic[_D]):
    """Dataclass returned by `finfo`."""
    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: _D

@dataclass
class iinfo_object(Generic[_D]):
    """Dataclass returned by `iinfo`."""
    bits: int
    max: int
    min: int
    dtype: _D

_T_co = TypeVar("_T_co", covariant=True)
class NestedSequence(Protocol[_T_co]):
    def __getitem__(self, key: int, /) -> Union[_T_co, 'NestedSequence[_T_co]']:
        ...

    def __len__(self, /) -> int:
        ...

class Info(Protocol[_Device, _D]):
    """Namespace returned by `__array_namespace_info__`."""

    def capabilities(self) -> Capabilities:
        ...

    def default_device(self) -> _Device:
        ...

    def default_dtypes(self, *, device: Optional[_Device] = None) -> DefaultDataTypes[_D]:
        ...

    def devices(self) -> Tuple[_Device, ...]:
        ...

    def dtypes(
        self, *, device: Optional[_Device] = None, kind: Optional[Union[str, Tuple[str, ...]]] = None
    ) -> DataTypes[_D]: # In the original signature there's no default parameters for `device` and `kind`, but we add them since they exist in `array_api_compat` modules
        ...


_A = TypeVar("_A", covariant=True)

class EigenResult(NamedTuple, Generic[_A]):
    eigenvalues: _A
    eigenvectors: _A


class QRResult(NamedTuple, Generic[_A]):
    Q: _A
    R: _A


class SlogdetResult(NamedTuple, Generic[_A]):
    sign: _A
    logabsdet: _A


class SVDResult(NamedTuple, Generic[_A]):
    U: _A
    S: _A
    Vh: _A


class UniqueAllResult(NamedTuple, Generic[_A]):
    values: _A
    indices: _A
    inverse_indices: _A
    counts: _A


class UniqueCountsResult(NamedTuple, Generic[_A]):
    values: _A
    counts: _A


class UniqueInverseResult(NamedTuple, Generic[_A]):
    values: _A
    inverse_indices: _A
