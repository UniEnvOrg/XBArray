from typing import Any, Optional, Union, Callable, Mapping, Sequence
from array_api_typing.typing_compat import ArrayAPINamespace as CompatNamespace, ArrayAPIArray as CompatArray, ArrayAPIDType as CompatDType
import array_api_compat
import dataclasses

__all__ = [
    "get_abbreviate_array_function",
    "get_map_fn_over_arrays_function",
    "get_map_fn_over_arrays_ex_function",
    "get_pad_dim_function",
]

def get_abbreviate_array_function(
    backend : CompatNamespace[CompatArray, Any, Any],
    default_integer_dtype : CompatDType,
    func_dtype_is_real_floating : Callable[[CompatDType], bool],
    func_dtype_is_real_integer : Callable[[CompatDType], bool],
    func_dtype_is_boolean : Callable[[CompatDType], bool],
):
    def abbreviate_array(array : CompatArray, try_cast_scalar : bool = True) -> Union[float, int, CompatArray]:
        """
        Abbreivates an array to a single element if possible.
        Or, if some dimensions are the same, abbreviates to a smaller array (but with the same number of dimensions).
        """
        if any(dim == 0 for dim in array.shape):
            return array  # nothing to abbreviate (and take() cannot index an empty axis)
        abbr_array = array
        idx = backend.zeros(1, dtype=default_integer_dtype, device=array_api_compat.device(abbr_array))
        for dim_i in range(len(array.shape)):
            first_elem = backend.take(abbr_array, idx, axis=dim_i)
            if backend.all(backend.equal(abbr_array, first_elem)):
                abbr_array = first_elem
            else:
                continue
        if try_cast_scalar:
            if all(i == 1 for i in abbr_array.shape):
                elem = abbr_array[tuple([0] * len(abbr_array.shape))]
                if func_dtype_is_real_floating(elem.dtype):
                    return float(elem)
                elif func_dtype_is_real_integer(elem.dtype):
                    return int(elem)
                elif func_dtype_is_boolean(elem.dtype):
                    return bool(elem)
                else:
                    raise ValueError(f"Abbreviated array element dtype must be a real floating or integer or boolean type, actual dtype: {elem.dtype}")
        return abbr_array
    return abbreviate_array

def _is_namedtuple(data : Any) -> bool:
    return isinstance(data, tuple) and hasattr(type(data), "_fields")

def _is_dataclass_instance(data : Any) -> bool:
    return dataclasses.is_dataclass(data) and not isinstance(data, type)

def _rebuild_dataclass(data : Any, values : Mapping[str, Any]) -> Any:
    # Shallow: nested dataclasses keep their type (dataclasses.asdict would turn them into dicts
    # and deep-copy every array); fields with init=False are left as they are
    return dataclasses.replace(data, **values)

def get_map_fn_over_arrays_function(
    is_backendarray : Callable[[Any], bool],
    fallback : Optional[Callable[[Any, Callable], Any]] = None,
):
    def map_fn_over_arrays(data : Any, func : Callable[[CompatArray], CompatArray]) -> Any:
        """
        Map a function to the data.
        """
        if is_backendarray(data):
            return func(data)
        elif _is_dataclass_instance(data):
            return _rebuild_dataclass(data, {
                f.name: map_fn_over_arrays(getattr(data, f.name), func)
                for f in dataclasses.fields(data) if f.init
            })
        elif isinstance(data, Mapping):
            ret = {k: map_fn_over_arrays(v, func) for k, v in data.items()}
            try:
                return type(data)(**ret)  # try to keep the same mapping type
            except:
                return ret
        elif _is_namedtuple(data):
            return type(data)(*(map_fn_over_arrays(v, func) for v in data))
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            ret = [map_fn_over_arrays(v, func) for v in data]
            try:
                return type(data)(ret)  # try to keep the same sequence type
            except:
                return ret
        elif fallback is not None:
            return fallback(data, func)
        else:
            return data
    return map_fn_over_arrays

def get_map_fn_over_arrays_ex_function(
    is_backendarray : Callable[[Any], bool],
    fallback : Optional[Callable[..., Any]] = None,
):
    def map_fn_over_arrays_ex(data : Any, *supp_data : Optional[Any], func : Callable[[CompatArray, Optional[Any]], CompatArray]) -> Any:
        """
        Map a function to the data with the support of another data.
        """
        if is_backendarray(data):
            return func(data, *supp_data)
        elif _is_dataclass_instance(data):
            def supp_field(supp_data_i, name):
                return getattr(supp_data_i, name) if _is_dataclass_instance(supp_data_i) else supp_data_i[name]
            return _rebuild_dataclass(data, {
                f.name: map_fn_over_arrays_ex(getattr(data, f.name), *(supp_field(s, f.name) for s in supp_data), func=func)
                for f in dataclasses.fields(data) if f.init
            })
        elif isinstance(data, Mapping):
            ret = {k: map_fn_over_arrays_ex(v, *(supp_data_i[k] for supp_data_i in supp_data), func=func) for k, v in data.items()}
            try:
                return type(data)(**ret)  # try to keep the same mapping type
            except:
                return ret
        elif _is_namedtuple(data):
            return type(data)(*(map_fn_over_arrays_ex(v, *(supp_data_i[i] for supp_data_i in supp_data), func=func) for i, v in enumerate(data)))
        elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            ret = [map_fn_over_arrays_ex(v, *(supp_data_i[i] for supp_data_i in supp_data), func=func) for i, v in enumerate(data)]
            try:
                return type(data)(ret)  # try to keep the same sequence type
            except:
                return ret
        elif fallback is not None:
            return fallback(data, *supp_data, func=func)
        else:
            return data
    return map_fn_over_arrays_ex

def get_pad_dim_function(
    backend : CompatNamespace[CompatArray, Any, Any],
):
    def pad_dim(x : CompatArray, dim : int, target_size : int, value : Union[float, int] = 0) -> CompatArray:
        size_at_target = x.shape[dim]
        if size_at_target > target_size:
            raise ValueError(f"Cannot pad dimension {dim} of size {size_at_target} to smaller target size {target_size}")
        if size_at_target == target_size:
            return x
        target_shape = list(x.shape)
        target_shape[dim] = target_size - size_at_target
        pad_value = backend.full(target_shape, value, dtype=x.dtype, device=array_api_compat.device(x))
        return backend.concat([x, pad_value], axis=dim)
    return pad_dim