try:
    import equinox  # noqa: F401
    import jax  # noqa: F401
    import optax  # noqa: F401
    import optimistix  # noqa: F401
except ImportError as e:
    raise ImportError(
        f"livn.optimization needs jax and its libraries ({e.name!r} is missing): "
        "`pip install livn[optimization]`"
    ) from e

from . import (
    checkpoint,
    distributions,
    fit,
    losses,
    metrics,
    surrogates,
    train,
    transforms,
)

__all__ = [
    "checkpoint",
    "distributions",
    "fit",
    "losses",
    "metrics",
    "surrogates",
    "train",
    "transforms",
]
