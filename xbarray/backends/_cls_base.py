from typing import TYPE_CHECKING, Generic

from .base import BArrayType, BDeviceType, BDtypeType, BRNGType

if TYPE_CHECKING:
    from .base import ComputeBackend

    class ComputeBackendImplCls(ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType], type):
        """Static API of the class objects populated by each implementation."""
else:
    class ComputeBackendImplCls(Generic[BArrayType, BDeviceType, BDtypeType, BRNGType], type):
        def __str__(self):
            return self.simplified_name

        def __repr__(self):
            return self.simplified_name
