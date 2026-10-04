import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward as original
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def allowed(mask):
    """Boolean view of a transformers attention mask: True where attention is allowed."""
    return mask if mask.dtype == torch.bool else mask == 0


def patched(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    q_len, kv_len = query.shape[2], key.shape[2]
    window = getattr(module, "sliding_window", None)
    prefill = q_len > 1 and q_len == kv_len and attention_mask is not None and attention_mask.dim() == 4
    if prefill and window and q_len > window:
        outs = []
        for s in range(0, q_len, window):                 # queries in chunks of the window size
            e = min(s + window, q_len)
            k0 = max(0, s - window + 1)                   # the first key this chunk can see
            out, _ = original(module, query[:, :, s:e], key[:, :, k0:e], value[:, :, k0:e],
                              attention_mask[:, :, s:e, k0:e], dropout=dropout, scaling=scaling, **kwargs)
            outs.append(out)
        return torch.cat(outs, dim=1), None
    if prefill and not window:
        ok = allowed(attention_mask)
        if ok.shape[0] == 1 and torch.equal(ok[0, 0], torch.ones_like(ok[0, 0]).tril()) and bool((ok == ok[:, :1]).all()):
            # a plain causal mask: drop it and pass the flag instead
            return original(module, query, key, value, None, dropout=dropout, scaling=scaling, is_causal=True, **kwargs)
    return original(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)


ALL_ATTENTION_FUNCTIONS.register("sdpa", patched)
