"""STNDT.

Upstream reference: https://github.com/trungle93/STNDT/blob/92ffe21c2042eb886389b7ebc97d300c2fd23cac/src/model.py
The history-only, action-conditioned forecasting is added on top.
"""

import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from equinox.nn._attention import dot_product_attention_weights
from pydantic import BaseModel, ConfigDict

from livn.optimization.distributions import (
    Moments,
    normal_log_prob,
    normal_sample,
    poisson_log_prob,
    poisson_sample,
)
from livn.optimization.losses import poisson_nll

DEFAULT_MASK_VAL = 30
UNMASKED_LABEL = -100
SUPPORTED_MODES = ["full", "timestep", "neuron", "timestep_only", "causal"]


def create_full_batch(batch, labels, heldout_spikes=None, forward_spikes=None):
    if heldout_spikes is not None:
        batch = jnp.concatenate([batch, heldout_spikes], axis=-1)
        labels = jnp.concatenate([labels, heldout_spikes], axis=-1)
    if forward_spikes is not None:
        batch = jnp.concatenate([batch, forward_spikes], axis=1)
        labels = jnp.concatenate([labels, forward_spikes], axis=1)
    return batch, labels


def create_full_batch_zero(batch, labels, heldout_spikes=None, forward_spikes=None):
    if heldout_spikes is not None:
        batch = jnp.concatenate([batch, jnp.zeros_like(heldout_spikes)], axis=-1)
        labels = jnp.concatenate([labels, heldout_spikes], axis=-1)
    if forward_spikes is not None:
        batch = jnp.concatenate([batch, jnp.zeros_like(forward_spikes)], axis=1)
        labels = jnp.concatenate([labels, forward_spikes], axis=1)
    return batch, labels


def expand_mask(mask, width):
    """Expand mask positions into contiguous spans using 1D convolution.

    Args:
        mask: Shape [N, T] where N is batch, T is sequence length.
              Binary mask with 1s to expand.
        width: Integer span width (how wide each 1 becomes).

    Returns:
        Expanded mask with same shape as input.
    """
    kernel = jnp.ones(width)
    mask_3d = mask[:, jnp.newaxis, :]
    kernel_3d = kernel[jnp.newaxis, jnp.newaxis, :]
    padding = width // 2

    dn = jax.lax.conv_dimension_numbers(
        mask_3d.shape, kernel_3d.shape, ("NCH", "OIH", "NCH")
    )

    expanded = jax.lax.conv_general_dilated(
        mask_3d,
        kernel_3d,
        window_strides=(1,),
        padding=((padding, padding),),
        dimension_numbers=dn,
    )

    expanded = jnp.clip(expanded, 0, 1)[:, 0, :]

    if width % 2 == 0:
        expanded = expanded[:, :-1]

    return expanded


def _expand_mask_dynamic(mask, width, max_span):
    branches = []
    for w in range(1, max_span + 1):

        def branch(m, _w=w):
            return expand_mask(m, _w)

        branches.append(branch)
    index = jnp.clip(jnp.asarray(width, dtype=jnp.int32) - 1, 0, max_span - 1)
    return jax.lax.switch(index, branches, mask).astype(jnp.bool_)


def create_mask(labels, mode, mask_ratio, key):
    if mode == "full":
        mask = jr.bernoulli(key=key, p=mask_ratio, shape=labels.shape)
    elif mode == "timestep":
        single_timestep = labels[:, :, 0]
        mask = jr.bernoulli(key=key, p=mask_ratio, shape=single_timestep.shape)
    elif mode == "neuron":
        single_neuron = labels[:, 0]
        mask = jr.bernoulli(key=key, p=mask_ratio, shape=single_neuron.shape)
    elif mode == "timestep_only":
        single_timestep = labels[0, :, 0]
        mask = jr.bernoulli(key=key, p=mask_ratio, shape=single_timestep.shape)
    elif mode == "causal":
        B, T = labels.shape[0], labels.shape[1]
        cutoffs = jr.randint(key, shape=(B,), minval=1, maxval=T)
        timestep_indices = jnp.arange(T)[None, :]  # (1, T)
        mask = timestep_indices >= cutoffs[:, None]  # (B, T)

    return mask


def process_mode_width_ratio(contrast_mode, config, expand_prob, key):
    keys = jr.split(key, 2)
    if contrast_mode:
        mode = config.contrast_mask_mode
        max_span = config.contrast_mask_max_span
        base_ratio = config.contrast_mask_ratio
    else:
        mode = config.mask_mode
        max_span = config.mask_max_span
        base_ratio = config.mask_ratio
    if max_span > 1:
        should_expand = (expand_prob > 0.0) & (jr.uniform(keys[0]) < expand_prob)
        random_width = jr.randint(keys[1], (), 1, max_span + 1)
        width = jnp.where(should_expand, random_width, 1)
        mask_ratio = jnp.where(width == 1, base_ratio, base_ratio / width)
    else:
        width = 1
        mask_ratio = base_ratio
    return mode, width, mask_ratio


def mask_batch(
    batch,
    contrast_mode,
    mask=None,
    max_spikes=DEFAULT_MASK_VAL - 1,
    should_mask=True,
    expand_prob=0.0,
    heldout_spikes=None,
    forward_spikes=None,
    config=None,
    key=None,
):
    if config is None:
        raise ValueError("mask_batch requires an STNDT configuration")
    if key is None:
        key = jr.PRNGKey(0)
    keys = jr.split(key, 6)
    mode, width, mask_ratio = process_mode_width_ratio(
        contrast_mode=contrast_mode, config=config, expand_prob=expand_prob, key=keys[0]
    )

    labels = batch
    batch_full, labels_full = create_full_batch(
        batch, labels, heldout_spikes, forward_spikes
    )
    spikes_full = batch_full

    if mask is None:
        mask = create_mask(labels, mode, mask_ratio, keys[1])
        mask_full = create_mask(labels_full, mode, mask_ratio, keys[5])
        mask = mask.astype(jnp.bool_)
        mask_full = mask_full.astype(jnp.bool_)

        max_span = (
            config.contrast_mask_max_span if contrast_mode else config.mask_max_span
        )
        if max_span > 1:
            mask = _expand_mask_dynamic(mask, width, max_span)
            mask_full = _expand_mask_dynamic(mask_full, width, max_span)

        if mode == "timestep":
            mask = jnp.broadcast_to(jnp.expand_dims(mask, 2), labels.shape)
            mask_full = jnp.broadcast_to(
                jnp.expand_dims(mask_full, 2), labels_full.shape
            )
        elif mode == "neuron":
            mask = jnp.broadcast_to(jnp.expand_dims(mask, 1), labels.shape)
            mask_full = jnp.broadcast_to(
                jnp.expand_dims(mask_full, 1), labels_full.shape
            )
        elif mode == "timestep_only":
            mask = jnp.broadcast_to(
                jnp.expand_dims(jnp.expand_dims(mask, 0), 2), labels.shape
            )
            mask_full = jnp.broadcast_to(
                jnp.expand_dims(jnp.expand_dims(mask_full, 0), 2), labels_full.shape
            )
        elif mode == "causal":
            mask = jnp.broadcast_to(jnp.expand_dims(mask, 2), labels.shape)
            mask_full = jnp.broadcast_to(
                jnp.expand_dims(mask_full, 2), labels_full.shape
            )
    elif mask.shape != labels.shape:
        raise ValueError("mask shape and labels must have same shape")

    labels = jnp.where(mask, labels, UNMASKED_LABEL)
    labels_full = jnp.where(mask_full, labels_full, UNMASKED_LABEL)

    if not should_mask:
        return batch, labels

    if not contrast_mode:
        indices_replaced = (
            jr.bernoulli(key=keys[2], p=config.mask_token_ratio, shape=labels.shape)
            & mask
        )
        indices_replaced_full = (
            jr.bernoulli(
                key=keys[2], p=config.mask_token_ratio, shape=labels_full.shape
            )
            & mask_full
        )
    else:
        indices_replaced = (
            jr.bernoulli(
                key=keys[2], p=config.contrast_mask_token_ratio, shape=labels.shape
            )
            & mask
        )
        indices_replaced_full = (
            jr.bernoulli(
                key=keys[2],
                p=config.contrast_mask_token_ratio,
                shape=labels_full.shape,
            )
            & mask_full
        )

    if config.use_zero_mask:
        batch = jnp.where(indices_replaced, 0, batch)
        batch_full = jnp.where(indices_replaced_full, 0, batch_full)
    else:
        batch = jnp.where(indices_replaced, max_spikes + 1, batch)
        batch_full = jnp.where(indices_replaced_full, max_spikes + 1, batch_full)

    if not contrast_mode:
        indices_random = (
            jr.bernoulli(key=keys[3], p=config.mask_random_ratio, shape=labels.shape)
            & mask
            & ~indices_replaced
        )
        indices_random_full = (
            jr.bernoulli(
                key=keys[3], p=config.mask_random_ratio, shape=labels_full.shape
            )
            & mask_full
            & ~indices_replaced_full
        )
    else:
        indices_random = (
            jr.bernoulli(
                key=keys[3], p=config.contrast_mask_random_ratio, shape=labels.shape
            )
            & mask
            & ~indices_replaced
        )
        indices_random_full = (
            jr.bernoulli(
                key=keys[3],
                p=config.contrast_mask_random_ratio,
                shape=labels_full.shape,
            )
            & mask_full
            & ~indices_replaced_full
        )

    random_spikes = jr.randint(
        key=keys[4],
        shape=labels.shape,
        dtype=jnp.int32,
        minval=0,
        maxval=jnp.array(jnp.max(batch), int),
    )
    random_spikes_full = jr.randint(
        key=keys[4],
        shape=labels_full.shape,
        dtype=jnp.int32,
        minval=0,
        maxval=jnp.array(jnp.max(batch_full), int),
    )

    batch = jnp.where(indices_random, random_spikes, batch)
    batch_full = jnp.where(indices_random_full, random_spikes_full, batch_full)
    masked_heldin = batch

    batch, labels = create_full_batch_zero(
        batch, labels, heldout_spikes=heldout_spikes, forward_spikes=forward_spikes
    )
    return batch, labels, masked_heldin, batch_full, labels_full, spikes_full


class STNDTConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    num_layers: int = 6
    num_heads: int = 8
    hidden_size: int = 128
    embed_dim: int = 1
    linear_embedder: bool = True
    learnable_position: bool = True
    position_offset: bool = False
    pre_norm: bool = False
    lograte: bool = True
    dropout: float = 0.1
    dropout_rates: float = 0.0
    dropout_embedding: float = 0.1
    activation: str = "relu"
    spike_log_init: bool = False
    scale_norm: bool = False
    full_context: bool = False
    context_forward: int = 0
    context_backward: int = -1
    context_wrap_initial: bool = False

    loss_type: str = "poisson"
    decoder_layers: int = 1
    max_spike_count: int | None = None

    use_contrast_projector: bool = False
    linear_projector: bool = True
    contrast_layer: str = "embedder"
    contrast_lambda: float = 0.1
    temperature: float = 0.07

    mask_mode: str = "full"
    mask_ratio: float = 0.25
    mask_max_span: int = 1
    mask_token_ratio: float = 1.0
    mask_random_ratio: float = 0.5
    use_zero_mask: bool = True
    contrast_mask_mode: str = "full"
    contrast_mask_ratio: float = 0.05
    contrast_mask_max_span: int = 1
    contrast_mask_token_ratio: float = 0.5
    contrast_mask_random_ratio: float = 0.5


class PositionalEncoding(eqx.Module):
    pe: jnp.ndarray
    dropout: eqx.nn.Dropout
    learnable: bool
    pos_embedding: eqx.nn.Embedding | None

    def __init__(self, config, trial_length, d_model, key=None):
        self.dropout = eqx.nn.Dropout(config.dropout_embedding)
        self.learnable = config.learnable_position

        position = jnp.arange(0, trial_length, dtype=jnp.float32).reshape(-1, 1)
        if config.position_offset:
            position = position + 1

        if self.learnable:
            self.pe = position.astype(jnp.int32).squeeze()
            embed_key = jr.split(key)[0] if key is not None else None
            self.pos_embedding = eqx.nn.Embedding(trial_length, d_model, key=embed_key)
        else:
            pe = jnp.zeros((trial_length, d_model))
            div_term = jnp.exp(
                jnp.arange(0, d_model, 2).astype(jnp.float32)
                * (-math.log(10000.0) / d_model)
            )
            pe = pe.at[:, 0::2].set(jnp.sin(position * div_term))
            if d_model % 2 == 0:
                pe = pe.at[:, 1::2].set(jnp.cos(position * div_term))
            else:
                pe = pe.at[:, 1::2].set(jnp.cos(position * div_term[:-1]))
            self.pe = pe
            self.pos_embedding = None

    def __call__(self, x, key=None):
        if self.learnable:
            assert self.pos_embedding is not None
            seq_len = x.shape[0]
            pos_indices = self.pe[:seq_len]
            x = x + jax.vmap(self.pos_embedding)(pos_indices)
        else:
            x = x + self.pe[: x.shape[0]]

        if key is not None:
            x = self.dropout(x, key=key)
        else:
            x = self.dropout(x, inference=True)
        return x


class MultiheadAttentionWithWeights(eqx.nn.MultiheadAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __call__(
        self,
        query,
        key_,
        value,
        mask=None,
        *,
        key=None,
        inference=None,
        deterministic=None,
        process_heads=None,
    ):
        if deterministic is not None:
            inference = deterministic

        query_seq_length, _ = query.shape
        kv_seq_length, _ = key_.shape
        kv_seq_length2, _ = value.shape
        if kv_seq_length != kv_seq_length2:
            raise ValueError("key and value must both be sequences of equal length.")

        query_heads = self._project(self.query_proj, query)
        key_heads = self._project(self.key_proj, key_)
        value_heads = self._project(self.value_proj, value)

        if process_heads is not None:
            q_shape, k_shape, v_shape = (
                query_heads.shape,
                key_heads.shape,
                value_heads.shape,
            )
            query_heads, key_heads, value_heads = process_heads(
                query_heads, key_heads, value_heads
            )
            if (
                query_heads.shape != q_shape
                or key_heads.shape != k_shape
                or value_heads.shape != v_shape
            ):
                raise ValueError(
                    "process_heads must not change the shape of the heads."
                )

        def attention_with_weights(query_h, key_h, value_h, mask=None, key=None):
            weights = dot_product_attention_weights(query_h, key_h, mask)
            if self.dropout is not None:
                weights = self.dropout(weights, key=key, inference=inference)
            attn = jnp.einsum("sS,Sd->sd", weights, value_h)
            return attn, weights

        keys = None if key is None else jax.random.split(key, query_heads.shape[1])

        if mask is not None and mask.ndim == 3:
            results = jax.vmap(attention_with_weights, in_axes=1, out_axes=1)(
                query_heads, key_heads, value_heads, mask=mask, key=keys
            )
        else:
            results = jax.vmap(
                partial(attention_with_weights, mask=mask), in_axes=1, out_axes=1
            )(query_heads, key_heads, value_heads, key=keys)

        attn, weights = results
        attn = attn.reshape(query_seq_length, -1)
        output = jax.vmap(self.output_proj)(attn)
        return output, weights.mean(axis=1)


class SpikeProjection(eqx.Module):
    linear: eqx.nn.Linear

    def __init__(self, num_neurons, n_embed, key=None):
        if key is None:
            key = jr.PRNGKey(1)
        self.linear = eqx.nn.Linear(
            in_features=num_neurons, out_features=n_embed, use_bias=False, key=key
        )

    def __call__(self, spike_counts):
        return jax.vmap(self.linear)(spike_counts)


class STNDTEncoder(eqx.Module):
    self_attn: eqx.nn.MultiheadAttention
    num_input: int
    trial_length: int
    spatial_self_attn: MultiheadAttentionWithWeights
    spatial_norm_1: eqx.nn.LayerNorm
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    activation: eqx.nn.PReLU | eqx.nn.Lambda
    linear1: eqx.nn.Linear
    dropout: eqx.nn.Dropout
    linear2: eqx.nn.Linear
    ts_norm1: eqx.nn.LayerNorm
    ts_norm2: eqx.nn.LayerNorm
    ts_linear1: eqx.nn.Linear
    ts_linear2: eqx.nn.Linear
    ts_dropout1: eqx.nn.Dropout
    ts_dropout2: eqx.nn.Dropout
    ts_dropout3: eqx.nn.Dropout
    dropout1: eqx.nn.Dropout
    dropout2: eqx.nn.Dropout

    config: STNDTConfig = eqx.field(static=True)

    def __init__(self, config, d_model, trial_length, key=None):
        if key is None:
            key = jr.PRNGKey(5)

        keys = jr.split(key, 3)
        self.self_attn = eqx.nn.MultiheadAttention(
            num_heads=config.num_heads,
            query_size=d_model,
            key_size=d_model,
            value_size=d_model,
            output_size=d_model,
            dropout_p=config.dropout,
            use_query_bias=True,
            use_key_bias=True,
            use_value_bias=True,
            use_output_bias=True,
            key=keys[0],
        )

        self.config = config
        self.num_input = d_model
        self.trial_length = trial_length
        self.spatial_self_attn = MultiheadAttentionWithWeights(
            num_heads=config.num_heads,
            query_size=trial_length,
            key_size=trial_length,
            value_size=trial_length,
            output_size=trial_length,
            dropout_p=0.0,
            use_query_bias=True,
            use_key_bias=True,
            use_value_bias=True,
            use_output_bias=True,
            key=keys[1],
        )
        self.spatial_norm_1 = eqx.nn.LayerNorm(self.trial_length)

        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.norm2 = eqx.nn.LayerNorm(d_model)

        activation_name = config.activation
        if activation_name == "prelu":
            self.activation = eqx.nn.PReLU()
        else:
            self.activation = eqx.nn.Lambda(jax.nn.relu)

        key_linear1, key_linear2, key3 = jr.split(keys[2], 3)

        self.linear1 = eqx.nn.Linear(d_model, self.config.hidden_size, key=key_linear1)
        self.dropout = eqx.nn.Dropout(self.config.dropout)
        self.linear2 = eqx.nn.Linear(self.config.hidden_size, d_model, key=key_linear2)

        self.ts_norm1 = eqx.nn.LayerNorm(d_model)
        self.ts_norm2 = eqx.nn.LayerNorm(d_model)
        key_ts_linear1, key_ts_linear2 = jr.split(key3, 2)
        self.ts_linear1 = eqx.nn.Linear(d_model, config.hidden_size, key=key_ts_linear1)
        self.ts_linear2 = eqx.nn.Linear(config.hidden_size, d_model, key=key_ts_linear2)
        self.ts_dropout1 = eqx.nn.Dropout(config.dropout)
        self.ts_dropout2 = eqx.nn.Dropout(config.dropout)
        self.ts_dropout3 = eqx.nn.Dropout(config.dropout)

        self.dropout1 = eqx.nn.Dropout(config.dropout)
        self.dropout2 = eqx.nn.Dropout(config.dropout)

    def get_input_size(self):
        return self.num_input

    def attend(self, src, context_mask=None, **kwargs):
        if "key" in kwargs:
            key = kwargs.pop("key")
            if key is not None:
                keys = jr.split(key, src.shape[0])
            else:
                keys = [None] * src.shape[0]

            def single_attend(src_single, key_single):
                return self.self_attn(
                    query=src_single,
                    key_=src_single,
                    value=src_single,
                    mask=context_mask,
                    key=key_single,
                )

            attn_res = jax.vmap(single_attend, in_axes=(0, 0), out_axes=0)(src, keys)
        else:
            attn_res = jax.vmap(
                lambda src_single: self.self_attn(
                    query=src_single,
                    key_=src_single,
                    value=src_single,
                    mask=context_mask,
                    inference=True,
                ),
                in_axes=0,
                out_axes=0,
            )(src)

        return attn_res

    def spatial_attend(self, src, context_mask=None, key=None, **kwargs):
        keys = jr.split(key, src.shape[0]) if key is not None else [None] * src.shape[0]

        def single_spatial_attend(src_single, key_single):
            return self.spatial_self_attn(
                query=src_single,
                key_=src_single,
                value=src_single,
                mask=context_mask,
                key=key_single,
            )

        results = jax.vmap(single_spatial_attend, in_axes=(0, 0), out_axes=(0, 0))(
            src, keys
        )
        output, weights = results
        return output, weights

    def __call__(
        self,
        src,
        spatial_src,
        src_mask=None,
        spatial_src_mask=None,
        key=None,
        prenorm=None,
    ):
        if key is None:
            key = jr.PRNGKey(6)

        if prenorm is None:
            prenorm = self.config.pre_norm

        keys = jr.split(key, 8)
        (
            key_t,
            key_drop_1,
            key_drop_ff1,
            key_drop_ff2,
            key_spatial,
            key_ts_drop1,
            key_ts_drop2,
            key_ts_drop3,
        ) = keys

        residual = src
        if prenorm:
            src = jax.vmap(jax.vmap(self.norm1))(src)

        t_out = self.attend(src, context_mask=src_mask, key=key_t)
        src = residual + (
            self.dropout1(t_out, key=key_drop_1)
            if key is not None
            else self.dropout1(t_out, inference=True)
        )

        if not prenorm:
            src = jax.vmap(jax.vmap(self.norm1))(src)
        residual = src
        if prenorm:
            src = jax.vmap(jax.vmap(self.norm2))(src)

        src2 = jax.vmap(jax.vmap(self.linear1))(src)
        src2 = jax.vmap(jax.vmap(self.activation))(src2)
        src2 = (
            self.dropout(src2, key=key_drop_ff1)
            if key is not None
            else self.dropout(src2, inference=True)
        )
        src2 = jax.vmap(jax.vmap(self.linear2))(src2)

        src = residual + (
            self.dropout(src2, key=key_drop_ff2)
            if key is not None
            else self.dropout(src2, inference=True)
        )

        if not prenorm:
            src = jax.vmap(jax.vmap(self.norm2))(src)

        _spatial_residual = spatial_src
        if prenorm:
            spatial_src = jax.vmap(jax.vmap(self.spatial_norm_1))(spatial_src)
        _spatial_out, spatial_weights = self.spatial_attend(
            src=spatial_src, context_mask=spatial_src_mask, key=key_spatial
        )

        ts_residual = src
        if prenorm:
            src = jax.vmap(jax.vmap(self.ts_norm1))(src)

        ts_out = jnp.matmul(spatial_weights, src.transpose(0, 2, 1)).transpose(0, 2, 1)
        ts_out = ts_residual + (
            self.ts_dropout1(ts_out, key=key_ts_drop1)
            if key is not None
            else self.ts_dropout1(ts_out, inference=True)
        )
        if not prenorm:
            ts_out = jax.vmap(jax.vmap(self.ts_norm1))(ts_out)

        ts_residual = ts_out
        if prenorm:
            ts_out = jax.vmap(jax.vmap(self.ts_norm2))(ts_out)

        ts_out = jax.vmap(jax.vmap(self.ts_linear1))(ts_out)
        ts_out = jax.vmap(jax.vmap(self.activation))(ts_out)
        ts_out = (
            self.ts_dropout2(ts_out, key=key_ts_drop2)
            if key is not None
            else self.ts_dropout2(ts_out, inference=True)
        )
        ts_out = jax.vmap(jax.vmap(self.ts_linear2))(ts_out)

        ts_out = ts_residual + (
            self.ts_dropout3(ts_out, key=key_ts_drop3)
            if key is not None
            else self.ts_dropout3(ts_out, inference=True)
        )
        if not prenorm:
            ts_out = jax.vmap(jax.vmap(self.ts_norm2))(ts_out)

        return (ts_out, spatial_weights, 0.0)


class STNDTEncoderStack(eqx.Module):
    layers: list
    norm: Callable | None
    config: STNDTConfig = eqx.field(static=True)

    def __init__(
        self,
        encoder_layer,
        config=None,
        num_layers=None,
        d_model=None,
        trial_length=None,
        norm=None,
        key=None,
    ):
        if config is None or num_layers is None:
            raise ValueError("encoder stack requires config and num_layers")
        keys = jr.split(key, num_layers) if key is not None else [None] * num_layers

        self.layers = [
            encoder_layer(
                config=config, d_model=d_model, trial_length=trial_length, key=keys[i]
            )
            for i in range(num_layers)
        ]

        self.config = config
        self.norm = norm

    def split_src(self, src):
        return src

    def extract_return_src(self, src):
        return src

    def __call__(
        self,
        src,
        spatial_src,
        mask=None,
        spatial_mask=None,
        return_outputs=False,
        return_weights=False,
        **kwargs,
    ):
        _value = src
        src = self.split_src(src)
        layer_outputs = []
        layer_weights = []
        layer_costs = []
        prenorm = self.config.pre_norm
        base_key = kwargs.get("key")
        for i, mod in enumerate(self.layers):
            if base_key is not None:
                kwargs = {**kwargs, "key": jr.fold_in(base_key, i)}
            if i == 0:
                src, weights, layer_cost = mod(
                    src,
                    spatial_src,
                    src_mask=mask,
                    spatial_src_mask=spatial_mask,
                    prenorm=prenorm,
                    **kwargs,
                )
            else:
                src, weights, layer_cost = mod(
                    src,
                    src.transpose(0, 2, 1),
                    src_mask=mask,
                    spatial_src_mask=spatial_mask,
                    prenorm=prenorm,
                    **kwargs,
                )
            if return_outputs:
                layer_outputs.append(src)
            layer_weights.append(weights)
            layer_costs.append(layer_cost)
        total_layer_cost = jnp.sum(jnp.array(layer_costs), axis=0)

        if not return_weights:
            layer_weights = None
        if not return_outputs:
            layer_outputs = None
        else:
            layer_outputs = jnp.stack(layer_outputs, axis=-1)

        return_src = self.extract_return_src(src)
        if self.norm is not None:
            return_src = jax.vmap(jax.vmap(self.norm))(return_src)

        return return_src, layer_outputs, layer_weights, total_layer_cost


class STNDT(eqx.Module):
    trial_length: int
    num_neurons: int
    num_input: int
    num_spatial_input: int
    scale: float
    spatial_scale: float
    n_views: int
    temperature: float
    contrast_lambda: float

    embedder: eqx.Module
    spatial_embedder: eqx.Module
    src_pos_encoder: PositionalEncoding
    spatial_pos_encoder: PositionalEncoding
    projector: eqx.Module
    spatial_projector: eqx.Module
    rate_dropout: eqx.nn.Dropout
    encoder: STNDTEncoderStack
    src_decoder: eqx.Module

    src_mask: dict | None = eqx.field(static=True)
    spatial_src_mask: dict | None = eqx.field(static=True)
    config: STNDTConfig = eqx.field(static=True)

    def __init__(self, config, trial_length, num_neurons, max_spikes, key=None):
        if key is None:
            key = jr.PRNGKey(0)

        self.config = config
        self.trial_length = trial_length
        self.num_neurons = num_neurons

        if config.full_context:
            self.src_mask = None
            self.spatial_src_mask = None
        else:
            self.src_mask = {}
            self.spatial_src_mask = {}

        self.num_input = self.num_neurons
        self.num_spatial_input = self.trial_length

        assert config.embed_dim in [0, 1], "EMBED_DIM must be 0 or 1 for STNDT"

        keys = jr.split(key, 10)

        if config.linear_embedder:
            self.embedder = eqx.nn.Sequential(
                [eqx.nn.Linear(self.num_neurons, self.num_input, key=keys[0])]
            )
            self.spatial_embedder = eqx.nn.Sequential(
                [eqx.nn.Linear(self.trial_length, self.num_spatial_input, key=keys[1])]
            )
        elif config.embed_dim == 0:
            self.embedder = eqx.nn.Identity()
            self.spatial_embedder = eqx.nn.Identity()
        else:
            num_embeddings = max_spikes + 2
            embed_dim = config.embed_dim

            if config.spike_log_init:
                embed_key1, embed_key2 = jr.split(keys[0])
                embed_weights = self.spike_log_embedding_init(
                    num_embeddings, embed_dim, embed_key1
                )
                spatial_embed_weights = self.spike_log_embedding_init(
                    num_embeddings, embed_dim, embed_key2
                )

                embedder_layer = eqx.nn.Embedding(
                    num_embeddings, embed_dim, key=keys[0]
                )
                embedder_layer = eqx.tree_at(
                    lambda m: m.weight, embedder_layer, embed_weights
                )

                spatial_embedder_layer = eqx.nn.Embedding(
                    num_embeddings, embed_dim, key=keys[1]
                )
                spatial_embedder_layer = eqx.tree_at(
                    lambda m: m.weight, spatial_embedder_layer, spatial_embed_weights
                )
            else:
                embedder_layer = eqx.nn.Embedding(
                    num_embeddings, embed_dim, key=keys[0]
                )
                spatial_embedder_layer = eqx.nn.Embedding(
                    num_embeddings, embed_dim, key=keys[1]
                )

            self.embedder = eqx.nn.Sequential(
                [
                    embedder_layer,
                    eqx.nn.Lambda(lambda x: x.reshape(*x.shape[:-2], -1)),
                ]
            )
            self.spatial_embedder = eqx.nn.Sequential(
                [
                    spatial_embedder_layer,
                    eqx.nn.Lambda(lambda x: x.reshape(*x.shape[:-2], -1)),
                ]
            )

        self.scale = math.sqrt(self.get_factor_size())
        self.spatial_scale = math.sqrt(self.get_factor_size(spatial=True))
        self.src_pos_encoder = PositionalEncoding(
            config, self.trial_length, self.get_factor_size(), key=keys[2]
        )
        self.spatial_pos_encoder = PositionalEncoding(
            config, self.num_neurons, self.trial_length, key=keys[3]
        )

        if config.use_contrast_projector:
            if config.linear_projector:
                self.projector = eqx.nn.Linear(
                    self.get_factor_size(), self.get_factor_size(), key=keys[4]
                )
                self.spatial_projector = eqx.nn.Linear(
                    self.get_factor_size(spatial=True),
                    self.get_factor_size(spatial=True),
                    key=keys[5],
                )
            else:
                proj_keys = jr.split(keys[4], 4)
                self.projector = eqx.nn.Sequential(
                    [
                        eqx.nn.Linear(self.get_factor_size(), 1024, key=proj_keys[0]),
                        eqx.nn.Lambda(eqx.nn.PReLU(init_alpha=0.01)),
                        eqx.nn.Linear(1024, self.get_factor_size(), key=proj_keys[1]),
                    ]
                )
                self.spatial_projector = eqx.nn.Sequential(
                    [
                        eqx.nn.Linear(
                            self.get_factor_size(spatial=True), 1024, key=proj_keys[2]
                        ),
                        eqx.nn.Lambda(eqx.nn.PReLU(init_alpha=0.01)),
                        eqx.nn.Linear(
                            1024, self.get_factor_size(spatial=True), key=proj_keys[3]
                        ),
                    ]
                )
        else:
            self.projector = eqx.nn.Identity()
            self.spatial_projector = eqx.nn.Identity()

        self.n_views = 2
        self.temperature = self.config.temperature
        self.contrast_lambda = self.config.contrast_lambda

        encoder_layer = self.get_encoder_layer()
        if self.config.scale_norm:
            norm = ScaleNorm(self.get_factor_size() ** 0.5)
        else:
            norm = eqx.nn.LayerNorm(self.get_factor_size())
        self.encoder = STNDTEncoderStack(
            encoder_layer=encoder_layer,
            config=config,
            num_layers=config.num_layers,
            d_model=self.get_factor_size(),
            trial_length=self.trial_length,
            norm=norm,
            key=keys[6],
        )

        self.rate_dropout = eqx.nn.Dropout(config.dropout_rates)

        src_decoder_layers_keys = jr.split(keys[7], 2)
        if config.loss_type == "poisson":
            if config.decoder_layers == 1:
                weight_shape = (self.get_factor_size(), self.num_neurons)
                bias_shape = (self.num_neurons,)
                weight, bias = self.spike_aware_decoder_init(
                    weight_shape, bias_shape, src_decoder_layers_keys[0]
                )

                decoder = eqx.nn.Linear(
                    self.get_factor_size(),
                    self.num_neurons,
                    key=src_decoder_layers_keys[0],
                )
                decoder = eqx.tree_at(
                    lambda m: (m.weight, m.bias), decoder, (weight, bias)
                )
                self.src_decoder = decoder
            else:
                src_decoder_layers = []

                first_layer = eqx.nn.Linear(
                    self.get_factor_size(), 16, key=src_decoder_layers_keys[0]
                )
                weight_shape = (self.get_factor_size(), 16)
                bias_shape = (16,)
                weight, bias = self.spike_aware_decoder_init(
                    weight_shape, bias_shape, src_decoder_layers_keys[0]
                )
                first_layer = eqx.tree_at(
                    lambda m: (m.weight, m.bias), first_layer, (weight, bias)
                )

                src_decoder_layers.append(first_layer)
                src_decoder_layers.append(eqx.nn.Lambda(jax.nn.relu))
                src_decoder_layers.append(
                    eqx.nn.Linear(16, self.num_neurons, key=src_decoder_layers_keys[1])
                )

                self.src_decoder = eqx.nn.Sequential(src_decoder_layers)

            if not config.lograte:
                self.src_decoder = eqx.nn.Sequential(
                    [self.src_decoder, eqx.nn.Lambda(jax.nn.relu)]
                )
        elif config.loss_type == "cel":
            self.src_decoder = eqx.nn.Sequential(
                [
                    eqx.nn.Linear(
                        self.get_factor_size(),
                        config.max_spike_count * self.num_neurons,
                        key=src_decoder_layers_keys[0],
                    )
                ]
            )
        elif config.loss_type == "mse":
            self.src_decoder = eqx.nn.Linear(
                self.get_factor_size(),
                self.num_neurons,
                key=src_decoder_layers_keys[0],
            )
        else:
            raise ValueError(f"Unsupported loss type: {config.loss_type}")

    def spike_aware_decoder_init(self, weight_shape, bias_shape, key, initrange=0.1):
        weight = jax.random.uniform(
            key, weight_shape, minval=-initrange, maxval=initrange
        )
        bias = jnp.zeros(bias_shape)
        return weight, bias

    def spike_log_embedding_init(self, num_embeddings, embed_dim, key, initrange=0.1):
        log_scale = jnp.log(jnp.arange(1, num_embeddings + 1, dtype=jnp.float32))
        log_scale = (log_scale - log_scale.mean()) / (log_scale[-1] - log_scale[0])
        log_scale = log_scale * initrange

        noise = jax.random.uniform(
            key,
            (num_embeddings, embed_dim),
            minval=-initrange / 10,
            maxval=initrange / 10,
        )

        return log_scale[:, None] + noise

    def info_nce_loss(self, features):
        batch_size = features.shape[0] // 2

        labels = jnp.concatenate(
            [jnp.arange(batch_size) for i in range(self.n_views)], axis=0
        )
        labels = (jnp.expand_dims(labels, 0) == jnp.expand_dims(labels, 1)).astype(
            jnp.float32
        )

        features = jax_normalize(features, dim=1)
        similarity_matrix = jnp.matmul(features, features.T)

        n = labels.shape[0]
        i_indices = jnp.repeat(jnp.arange(n), n - 1)
        j_indices = jnp.concatenate(
            [jnp.concatenate([jnp.arange(i), jnp.arange(i + 1, n)]) for i in range(n)]
        )

        off_diag_labels = labels[i_indices, j_indices]
        off_diag_similarities = similarity_matrix[i_indices, j_indices]

        off_diag_labels = off_diag_labels.reshape(n, n - 1)
        off_diag_similarities = off_diag_similarities.reshape(n, n - 1)

        positives = jnp.where(
            off_diag_labels == 1,
            off_diag_similarities,
            -jnp.inf,
        ).max(axis=1, keepdims=True)

        negatives = jnp.where(
            off_diag_labels == 0,
            off_diag_similarities,
            -jnp.inf,
        )

        logits = jnp.concatenate([positives, negatives], axis=1)
        labels = jnp.zeros(logits.shape[0], dtype=jnp.int32)

        logits = logits / self.temperature
        return logits, labels

    def get_factor_size(self, spatial=False):
        if spatial:
            return self.num_spatial_input
        return self.num_input

    def get_hidden_size(self):
        return self.num_input

    def get_encoder_layer(self):
        return STNDTEncoder

    def get_encoder(self):
        return STNDTEncoderStack

    def _generate_context_mask(self, size, expose_ic=True, spatial=False):
        if self.config.full_context:
            return None

        context_forward = self.config.context_forward
        context_backward = self.config.context_backward
        if context_forward < 0:
            context_forward = size

        mask = jnp.triu(jnp.ones((size, size), dtype=bool), k=-context_forward).T

        if context_backward > 0:
            back_mask = jnp.triu(
                jnp.ones((size, size), dtype=bool), k=-context_backward
            )
            mask = mask & back_mask

            if expose_ic and self.config.context_wrap_initial:
                initial_mask = jnp.triu(
                    jnp.ones((context_backward, context_backward), dtype=bool)
                )
                mask = mask.at[:context_backward, :context_backward].set(
                    mask[:context_backward, :context_backward] | initial_mask
                )

        return mask

    def forward(
        self,
        src,
        mask_labels=None,
        contrast_src1=None,
        contrast_src2=None,
        val_phase=False,
        compute_loss=True,
        key=None,
        **kwargs,
    ):
        """Forward pass through the STNDT model.

        Args:
            src: Input tensor of shape (B, T, N)
            mask_labels: Target labels for loss computation.
            contrast_src1: First contrastive view (optional)
            contrast_src2: Second contrastive view (optional)
            val_phase: If True, run in validation mode (no dropout)
            compute_loss: If True, compute and return loss.
            key: PRNG key for dropout

        Returns:
            If compute_loss=False:
                (decoder_rates, encoder_output)
            If compute_loss=True and val_phase=False:
                (loss, (masked_decoder_loss, contrast_loss, decoder_rates))
            If compute_loss=True and val_phase=True:
                (loss, masked_decoder_loss, contrast_loss, decoder_rates,
                 layer_weights, layer_outputs)
        """
        self = eqx.nn.inference_mode(self, value=val_phase)
        if key is None:
            key = jr.PRNGKey(1)

        def position(module, values, salt):
            position_keys = jr.split(jr.fold_in(key, salt), values.shape[0])
            return jax.vmap(lambda value, draw_key: module(value, key=draw_key))(
                values, position_keys
            )

        spatial_src = src.transpose(0, 2, 1)

        if self.config.linear_embedder:
            spatial_src = (
                jax.vmap(jax.vmap(self.spatial_embedder))(spatial_src)
                * self.spatial_scale
            )
        elif self.config.embed_dim == 0:
            spatial_src = (
                jax.vmap(self.spatial_embedder)(spatial_src) * self.spatial_scale
            )
        else:
            spatial_src = jax.vmap(jax.vmap(jax.vmap(self.spatial_embedder)))(
                spatial_src
            )
            spatial_src = spatial_src.astype(jnp.float32) * self.spatial_scale
            spatial_src = spatial_src.squeeze(-1)
        spatial_src = position(self.spatial_pos_encoder, spatial_src, 10)

        if self.config.linear_embedder:
            src = jax.vmap(jax.vmap(self.embedder))(src) * self.scale
        elif self.config.embed_dim == 0:
            src = jax.vmap(self.embedder)(src) * self.scale
        else:
            src = jax.vmap(jax.vmap(jax.vmap(self.embedder)))(src) * self.scale
            src = src.squeeze(-1)
        src = position(self.src_pos_encoder, src, 11)

        src_mask = self._generate_context_mask(src.shape[1])
        spatial_src_mask = None
        (encoder_output, layer_outputs, layer_weights, _) = self.encoder(
            src=src,
            spatial_src=spatial_src,
            mask=src_mask,
            spatial_mask=spatial_src_mask,
            key=jr.fold_in(key, 12),
            **kwargs,
        )
        if key is None:
            key = jr.PRNGKey(1)

        key, subkey1, subkey2, subkey3, _subkey4 = jr.split(key, 5)

        encoder_output = (
            self.rate_dropout(encoder_output, key=subkey1)
            if not val_phase
            else self.rate_dropout(encoder_output, inference=True)
        )
        decoder_output = jax.vmap(jax.vmap(self.src_decoder))(encoder_output)

        if not compute_loss:
            return (decoder_output, encoder_output)

        if contrast_src1 is not None and contrast_src2 is not None:
            spatial_contrast1 = contrast_src1.transpose(0, 2, 1)
            if self.config.linear_embedder:
                spatial_contrast_embedded1 = (
                    jax.vmap(jax.vmap(self.spatial_embedder))(spatial_contrast1)
                    * self.spatial_scale
                )
            elif self.config.embed_dim == 0:
                spatial_contrast_embedded1 = (
                    jax.vmap(self.spatial_embedder)(spatial_contrast1)
                    * self.spatial_scale
                )
            else:
                spatial_contrast_embedded1 = jax.vmap(
                    jax.vmap(jax.vmap(self.spatial_embedder))
                )(spatial_contrast1)
                spatial_contrast_embedded1 = (
                    spatial_contrast_embedded1.astype(jnp.float32) * self.spatial_scale
                )
                spatial_contrast_embedded1 = spatial_contrast_embedded1.squeeze(-1)
            spatial_contrast1 = position(
                self.spatial_pos_encoder, spatial_contrast_embedded1, 20
            )

            contrast_src1 = contrast_src1
            if self.config.linear_embedder:
                contrast_src_embedded1 = (
                    jax.vmap(jax.vmap(self.embedder))(contrast_src1) * self.scale
                )
            elif self.config.embed_dim == 0:
                contrast_src_embedded1 = (
                    jax.vmap(self.embedder)(contrast_src1) * self.scale
                )
            else:
                contrast_src_embedded1 = (
                    jax.vmap(jax.vmap(jax.vmap(self.embedder)))(contrast_src1)
                    * self.scale
                )
                contrast_src_embedded1 = contrast_src_embedded1.squeeze(-1)
            contrast_src1 = position(self.src_pos_encoder, contrast_src_embedded1, 21)
            contrast_mask1 = self._generate_context_mask(contrast_src1.shape[1])
            spatial_contrast_mask1 = None

            (encoder_output_contrast1, layer_outputs_contrast1, _, _) = self.encoder(
                contrast_src1,
                spatial_contrast1,
                contrast_mask1,
                spatial_contrast_mask1,
                key=jr.fold_in(key, 22),
                **kwargs,
            )
            encoder_output_contrast1 = (
                self.rate_dropout(encoder_output_contrast1, key=subkey2)
                if not val_phase
                else self.rate_dropout(encoder_output_contrast1, inference=True)
            )

            spatial_contrast2 = contrast_src2.transpose(0, 2, 1)
            if self.config.linear_embedder:
                spatial_contrast_embedded2 = (
                    jax.vmap(jax.vmap(self.spatial_embedder))(spatial_contrast2)
                    * self.spatial_scale
                )
            elif self.config.embed_dim == 0:
                spatial_contrast_embedded2 = (
                    jax.vmap(self.spatial_embedder)(spatial_contrast2)
                    * self.spatial_scale
                )
            else:
                spatial_contrast_embedded2 = jax.vmap(
                    jax.vmap(jax.vmap(self.spatial_embedder))
                )(spatial_contrast2)
                spatial_contrast_embedded2 = (
                    spatial_contrast_embedded2.astype(jnp.float32) * self.spatial_scale
                )
                spatial_contrast_embedded2 = spatial_contrast_embedded2.squeeze(-1)
            spatial_contrast2 = position(
                self.spatial_pos_encoder, spatial_contrast_embedded2, 30
            )

            contrast_src2 = contrast_src2
            if self.config.linear_embedder:
                contrast_src_embedded2 = (
                    jax.vmap(jax.vmap(self.embedder))(contrast_src2) * self.scale
                )
            elif self.config.embed_dim == 0:
                contrast_src_embedded2 = (
                    jax.vmap(self.embedder)(contrast_src2) * self.scale
                )
            else:
                contrast_src_embedded2 = (
                    jax.vmap(jax.vmap(jax.vmap(self.embedder)))(contrast_src2)
                    * self.scale
                )
                contrast_src_embedded2 = contrast_src_embedded2.squeeze(-1)
            contrast_src2 = position(self.src_pos_encoder, contrast_src_embedded2, 31)
            contrast_mask2 = self._generate_context_mask(contrast_src2.shape[1])
            spatial_contrast_mask2 = None
            (encoder_output_contrast2, layer_outputs_contrast2, _, _) = self.encoder(
                contrast_src2,
                spatial_contrast2,
                contrast_mask2,
                spatial_contrast_mask2,
                key=jr.fold_in(key, 32),
                **kwargs,
            )
            encoder_output_contrast2 = (
                self.rate_dropout(encoder_output_contrast2, key=subkey3)
                if not val_phase
                else self.rate_dropout(encoder_output_contrast2, inference=True)
            )

            decoder_output_contrast1 = jax.vmap(jax.vmap(self.src_decoder))(
                encoder_output_contrast1
            )
            decoder_output_contrast2 = jax.vmap(jax.vmap(self.src_decoder))(
                encoder_output_contrast2
            )

            if self.config.contrast_layer == "embedder":
                out1 = contrast_src_embedded1
                out2 = contrast_src_embedded2
            elif self.config.contrast_layer == "decoder":
                out1 = decoder_output_contrast1
                out2 = decoder_output_contrast2
            else:
                out1 = layer_outputs_contrast1[self.config.contrast_layer]
                out2 = layer_outputs_contrast2[self.config.contrast_layer]

            out1 = self.projector(out1)
            out1 = out1.reshape(out1.shape[0], -1)
            out2 = self.projector(out2)
            out2 = out2.reshape(out2.shape[0], -1)

            features = jnp.concatenate([out1, out2], axis=0)
            logits, labels = self.info_nce_loss(features)

            if not val_phase:
                contrast_loss = optax.softmax_cross_entropy_with_integer_labels(
                    logits, labels
                )
                contrast_loss = jnp.mean(contrast_loss) * self.contrast_lambda
            else:
                contrast_loss = (
                    optax.softmax_cross_entropy_with_integer_labels(logits, labels)
                    * self.contrast_lambda
                )

            if self.config.contrast_layer == "embedder":
                out1 = spatial_contrast_embedded1
                out2 = spatial_contrast_embedded2
                out1 = self.spatial_projector(out1)
                out1 = out1.reshape(out1.shape[0], -1)
                out2 = self.spatial_projector(out2)
                out2 = out2.reshape(out2.shape[0], -1)

                features = jnp.concatenate([out1, out2], axis=0)
                logits, labels = self.info_nce_loss(features)
                if not val_phase:
                    contrast_loss = (
                        contrast_loss
                        + jnp.mean(
                            optax.softmax_cross_entropy_with_integer_labels(
                                logits, labels
                            )
                        )
                        * self.contrast_lambda
                    )
                else:
                    contrast_loss = (
                        contrast_loss
                        + optax.softmax_cross_entropy_with_integer_labels(
                            logits, labels
                        )
                        * self.contrast_lambda
                    )
        else:
            contrast_loss = 0.0

        if self.config.loss_type == "poisson":
            decoder_rates = decoder_output
            log_rates = (
                decoder_rates
                if self.config.lograte
                else jnp.log(jnp.maximum(decoder_rates, 1e-8))
            )
            assert mask_labels is not None
            decoder_loss = poisson_nll(
                log_rates, mask_labels, clip=None, reduction="none"
            )
        elif self.config.loss_type == "mse":
            decoder_rates = decoder_output
            decoder_loss = (decoder_rates - mask_labels) ** 2

        valid_mask = jnp.where(mask_labels != UNMASKED_LABEL, 1.0, 0.0)
        valid_losses = jnp.where(valid_mask, decoder_loss, 0.0)

        if not val_phase:
            num_valid = jnp.sum(valid_mask)
            masked_decoder_loss = jnp.sum(valid_losses) / num_valid
            loss = masked_decoder_loss + contrast_loss
        else:
            masked_decoder_loss = valid_losses
            loss = masked_decoder_loss

        if not val_phase:
            return (
                loss,
                (masked_decoder_loss, contrast_loss, decoder_rates),
            )
        return (
            loss,
            masked_decoder_loss,
            contrast_loss,
            decoder_rates,
            layer_weights,
            layer_outputs,
        )


class ScaleNorm(eqx.Module):
    scale: jnp.ndarray
    eps: float

    def __init__(self, scale, eps=1e-5):
        self.scale = jnp.array(scale)
        self.eps = eps

    def __call__(self, x):
        norm = self.scale / jnp.linalg.norm(x, axis=-1, keepdims=True).clip(
            min=self.eps
        )
        return x * norm


def jax_normalize(x, dim=-1, eps=1e-12):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=dim, keepdims=True), eps)


class STNDTState(NamedTuple):
    observations: jax.Array
    actions: jax.Array


class CausalSTNDT(eqx.Module):
    core: STNDT
    action_projection: eqx.nn.Linear
    observation_projection: eqx.nn.Linear
    output_projection: eqx.nn.Linear
    conditional_readout: eqx.nn.Linear
    log_variance: jax.Array
    n_observations: int = eqx.field(static=True)
    n_actions: int = eqx.field(static=True)
    context: int = eqx.field(static=True)
    num_layers: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    feature_size: int = eqx.field(static=True)
    observation_kind: str = eqx.field(static=True)

    def __init__(
        self,
        n_observations,
        n_actions,
        *,
        context=7,
        num_layers=1,
        num_heads=1,
        observation_kind="count",
        feature_size=None,
        key,
    ):
        if num_heads < 1 or context < 1 or (context + 1) % num_heads:
            raise ValueError("context+1 must be divisible by positive num_heads")
        if n_observations < 1 or n_actions < 0:
            raise ValueError("invalid observation/action dimensions")
        if feature_size is None:
            feature_size = max(8, n_observations)
            feature_size += (-feature_size) % num_heads
        if feature_size < 2 or feature_size % num_heads:
            raise ValueError(
                "feature_size must be at least two and divisible by num_heads"
            )
        self.feature_size = feature_size
        if observation_kind not in ("count", "continuous"):
            raise ValueError("observation_kind must be count or continuous")
        self.n_observations, self.n_actions = n_observations, n_actions
        self.context, self.num_layers, self.num_heads = context, num_layers, num_heads
        self.observation_kind = observation_kind
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        config = STNDTConfig(
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=0.0,
            dropout_embedding=0.0,
            dropout_rates=0.0,
            context_forward=0,
            context_backward=-1,
            full_context=True,
            loss_type="mse",
            pre_norm=True,
        )
        self.core = STNDT(config, context + 1, feature_size, 100, key=k1)
        self.action_projection = eqx.nn.Linear(n_actions, feature_size, key=k2)
        self.observation_projection = eqx.nn.Linear(
            n_observations, feature_size, key=k4
        )
        self.output_projection = eqx.nn.Linear(feature_size, n_observations, key=k5)
        self.conditional_readout = eqx.nn.Linear(
            n_observations + n_actions, n_observations, key=k3
        )
        self.log_variance = jnp.zeros(n_observations)

    def initial_state(self, history):
        dtype = self.observation_projection.weight.dtype
        history = STNDTState(
            jnp.asarray(history.observations, dtype),
            jnp.asarray(history.actions, dtype),
        )
        padding = max(0, self.context - len(history.observations))
        return STNDTState(
            jnp.pad(history.observations, ((padding, 0), (0, 0)))[-self.context :],
            jnp.pad(history.actions, ((padding, 0), (0, 0)))[-self.context :],
        )

    def next_distribution(self, history, action):
        observations = jnp.concatenate(
            (history.observations, jnp.zeros((1, self.n_observations)))
        )
        actions = jnp.concatenate((history.actions, action[None]))
        inputs = jax.vmap(self.observation_projection)(observations) + jax.vmap(
            self.action_projection
        )(actions)
        raw, _ = self.core.forward(inputs[None], val_phase=True, compute_loss=False)

        value = self.output_projection(raw[0, -1]) + self.conditional_readout(
            jnp.concatenate((history.observations[-1], action))
        )
        if self.observation_kind == "count":
            mean = jax.nn.softplus(value) + 1e-5
            return Moments(mean, mean)
        return Moments(value, jax.nn.softplus(self.log_variance) + 1e-5)

    @staticmethod
    def advance(history, action, observation):
        observation = jnp.asarray(observation, history.observations.dtype)
        action = jnp.asarray(action, history.actions.dtype)
        return STNDTState(
            jnp.concatenate((history.observations[1:], observation[None])),
            jnp.concatenate((history.actions[1:], action[None])),
        )

    def predict(self, history, actions):
        def step(state, action):
            distribution = self.next_distribution(state, action)
            return self.advance(state, action, distribution.mean), distribution

        _, distributions = jax.lax.scan(step, self.initial_state(history), actions)
        return distributions

    def sample(self, history, actions, n_samples, *, key):
        def trajectory(key):
            def step(state, inputs):
                action, draw_key = inputs
                distribution = self.next_distribution(state, action)
                observation = (
                    poisson_sample(distribution.mean, key=draw_key, sample_shape=(1,))
                    if self.observation_kind == "count"
                    else normal_sample(
                        distribution.mean,
                        distribution.variance,
                        key=draw_key,
                        sample_shape=(1,),
                    )
                )[0].astype(state.observations.dtype)
                return self.advance(state, action, observation), observation

            _, observations = jax.lax.scan(
                step,
                self.initial_state(history),
                (actions, jax.random.split(key, len(actions))),
            )
            return observations

        return jax.vmap(trajectory)(jax.random.split(key, n_samples))

    def _observed_distributions(self, history, actions, observations):
        def step(state, inputs):
            action, observation = inputs
            distribution = self.next_distribution(state, action)
            return self.advance(state, action, observation), distribution

        _, distributions = jax.lax.scan(
            step, self.initial_state(history), (actions, observations)
        )
        return distributions

    def conditional_means(self, history, actions, observations):
        return self._observed_distributions(history, actions, observations).mean

    def score(self, history, actions, observations):
        distributions = self._observed_distributions(history, actions, observations)
        densities = (
            poisson_log_prob(distributions.mean, observations)
            if self.observation_kind == "count"
            else normal_log_prob(
                distributions.mean, distributions.variance, observations
            )
        )
        return densities.sum()

    def config(self):
        return {
            "n_observations": self.n_observations,
            "n_actions": self.n_actions,
            "context": self.context,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "feature_size": self.feature_size,
            "observation_kind": self.observation_kind,
        }

    @classmethod
    def make(
        cls,
        n_channels: int,
        n_actions: int,
        *,
        context: int = 10,
        train_obs=None,
        observation_kind: str = "count",
        key=None,
        **kwargs,
    ):
        del train_obs
        ctx = min(context, 7)
        kwargs.setdefault("num_layers", 1)
        kwargs.setdefault("num_heads", 2 if (ctx + 1) % 2 == 0 else 1)
        return cls(
            n_channels,
            n_actions,
            context=ctx,
            observation_kind=observation_kind,
            key=key,
            **kwargs,
        )

    def fit_spec(self):
        from livn.optimization.fit import select

        return {
            "params": select(
                self,
                arrays_only=True,
                exclude=lambda model: (
                    model.core.src_pos_encoder.pe,
                    model.core.spatial_pos_encoder.pe,
                ),
            )
        }
