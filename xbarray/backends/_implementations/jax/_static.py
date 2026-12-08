"""Present JAX's fixed-size repeat with the shared output_size keyword."""
import jax.numpy as _jnp


def repeat(x, repeats, /, *, axis=None, output_size=None, **kwargs):
    """Repeat elements. Under jit, output_size must be static and match the total."""
    if output_size is not None:
        if "total_repeat_length" in kwargs:
            raise TypeError("specify only output_size or total_repeat_length")
        kwargs["total_repeat_length"] = output_size
    return _jnp.repeat(x, repeats, axis=axis, **kwargs)
