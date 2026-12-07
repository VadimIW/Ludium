"""PyTorch SDPA implementations of Direct3D-V3's packed attention calls.

Each packed item is an independent, unpadded sequence. Splitting by the
provided cumulative offsets preserves the FlashAttention reference semantics.
"""

import torch
from torch.nn.functional import scaled_dot_product_attention


def _attention(query, key, value):
    result = scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
    )
    return result.transpose(1, 2)


def _sequence_ranges(offsets):
    values = offsets.tolist()
    return [slice(start, end) for start, end in zip(values[:-1], values[1:])]


def flash_attn_qkvpacked_func(query_key_value):
    return _attention(*query_key_value.unbind(dim=2))


def flash_attn_varlen_qkvpacked_func(query_key_value, cumulative_lengths, _max_sequence_length):
    return torch.cat([
        flash_attn_qkvpacked_func(query_key_value[sequence].unsqueeze(0)).squeeze(0)
        for sequence in _sequence_ranges(cumulative_lengths)
    ])


def flash_attn_varlen_kvpacked_func(
    query, key_value, query_offsets, key_value_offsets, _max_query_length, _max_key_value_length,
):
    return torch.cat([
        _attention(
            query[query_sequence].unsqueeze(0),
            *key_value[key_value_sequence].unsqueeze(0).unbind(dim=2),
        ).squeeze(0)
        for query_sequence, key_value_sequence in zip(
            _sequence_ranges(query_offsets), _sequence_ranges(key_value_offsets), strict=True,
        )
    ])
