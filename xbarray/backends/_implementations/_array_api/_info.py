"""Host-only dtype metadata shared by the Array API namespaces."""
from typing import Any, NamedTuple


class FInfo(NamedTuple):
    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: Any
    resolution: float

    @property
    def tiny(self):
        return self.smallest_normal
