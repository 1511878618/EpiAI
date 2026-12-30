from math import sqrt

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat
from reformer_pytorch import LSHSelfAttention

from EpiAI._compat import legacy_keywords, legacy_methods

from .utils.masking import ProbMask, TriangularCausalMask


class DSAttention(nn.Module):
    """De-stationary Attention"""

    def __init__(
        self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False
    ):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        batch_size, length, num_heads, head_dim = queries.shape
        _, source_length, _, dimension = values.shape
        scale = self.scale or 1.0 / sqrt(head_dim)

        tau = 1.0 if tau is None else tau.unsqueeze(1).unsqueeze(1)  # B x 1 x 1 x 1
        delta = 0.0 if delta is None else delta.unsqueeze(1).unsqueeze(1)  # B x 1 x 1 x S

        # De-stationary Attention, rescaling pre-softmax score with learned de-stationary factors
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) * tau + delta

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(batch_size, length, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        matrix = self.dropout(torch.softmax(scale * scores, dim=-1))
        value_tensor = torch.einsum("bhls,bshd->blhd", matrix, values)

        if self.output_attention:
            return value_tensor.contiguous(), matrix
        else:
            return value_tensor.contiguous(), None


class FullAttention(nn.Module):
    def __init__(
        self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False
    ):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        batch_size, length, num_heads, head_dim = queries.shape
        _, source_length, _, dimension = values.shape
        scale = self.scale or 1.0 / sqrt(head_dim)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(batch_size, length, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        matrix = self.dropout(torch.softmax(scale * scores, dim=-1))
        value_tensor = torch.einsum("bhls,bshd->blhd", matrix, values)

        if self.output_attention:
            return value_tensor.contiguous(), matrix
        else:
            return value_tensor.contiguous(), None


@legacy_methods(_prob_QK="_prob_qk")
class ProbAttention(nn.Module):
    def __init__(
        self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False
    ):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    @legacy_keywords(Q="queries", K="keys")
    def _prob_qk(self, queries, keys, sample_k, n_top):  # n_top: c*ln(L_q)
        # Q [B, H, L, D]
        batch_size, num_heads, key_length, head_dim = keys.shape
        _, _, query_length, _ = queries.shape

        # calculate the sampled Q_K
        k_expand = keys.unsqueeze(-3).expand(
            batch_size, num_heads, query_length, key_length, head_dim
        )
        # real U = U_part(factor*ln(L_k))*L_q
        index_sample = torch.randint(key_length, (query_length, sample_k))
        k_sample = k_expand[:, :, torch.arange(query_length).unsqueeze(1), index_sample, :]
        q_k_sample = torch.matmul(queries.unsqueeze(-2), k_sample.transpose(-2, -1)).squeeze()

        # find the Top_k query with sparisty measurement
        size = q_k_sample.max(-1)[0] - torch.div(q_k_sample.sum(-1), key_length)
        m_top = size.topk(n_top, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        q_reduce = queries[
            torch.arange(batch_size)[:, None, None],
            torch.arange(num_heads)[None, :, None],
            m_top,
            :,
        ]  # factor*ln(L_q)
        q_k = torch.matmul(q_reduce, keys.transpose(-2, -1))  # factor*ln(L_q)*L_k

        return q_k, m_top

    @legacy_keywords(V="values", L_Q="query_length")
    def _get_initial_context(self, values, query_length):
        batch_size, num_heads, value_length, dimension = values.shape
        if not self.mask_flag:
            # V_sum = V.sum(dim=-2)
            v_sum = values.mean(dim=-2)
            contex = (
                v_sum.unsqueeze(-2)
                .expand(batch_size, num_heads, query_length, v_sum.shape[-1])
                .clone()
            )
        else:  # use mask
            # requires that L_Q == L_V, i.e. for self-attention only
            assert query_length == value_length
            contex = values.cumsum(dim=-2)
        return contex

    @legacy_keywords(V="values", L_Q="query_length")
    def _update_context(self, context_in, values, scores, index, query_length, attn_mask):
        batch_size, num_heads, value_length, dimension = values.shape

        if self.mask_flag:
            attn_mask = ProbMask(
                batch_size, num_heads, query_length, index, scores, device=values.device
            )
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = torch.softmax(scores, dim=-1)  # nn.Softmax(dim=-1)(scores)

        context_in[
            torch.arange(batch_size)[:, None, None],
            torch.arange(num_heads)[None, :, None],
            index,
            :,
        ] = torch.matmul(attn, values).type_as(context_in)
        if self.output_attention:
            attns = (
                (torch.ones([batch_size, num_heads, value_length, value_length]) / value_length)
                .type_as(attn)
                .to(attn.device)
            )
            attns[
                torch.arange(batch_size)[:, None, None],
                torch.arange(num_heads)[None, :, None],
                index,
                :,
            ] = attn
            return context_in, attns
        else:
            return context_in, None

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        batch_size, query_length, num_heads, dimension = queries.shape
        _, key_length, _, _ = keys.shape

        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        sample_count = self.factor * np.ceil(np.log(key_length)).astype("int").item()  # c*ln(L_k)
        u = self.factor * np.ceil(np.log(query_length)).astype("int").item()  # c*ln(L_q)

        sample_count = sample_count if sample_count < key_length else key_length
        u = u if u < query_length else query_length

        scores_top, index = self._prob_QK(queries, keys, sample_k=sample_count, n_top=u)

        # add scale factor
        scale = self.scale or 1.0 / sqrt(dimension)
        if scale is not None:
            scores_top = scores_top * scale
        # get the context
        context = self._get_initial_context(values, query_length)
        # update the context with selected top_k queries
        context, attn = self._update_context(
            context, values, scores_top, index, query_length, attn_mask
        )

        return context.contiguous(), attn


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        batch_size, length, _ = queries.shape
        _, source_length, _ = keys.shape
        num_heads = self.n_heads

        queries = self.query_projection(queries).view(batch_size, length, num_heads, -1)
        keys = self.key_projection(keys).view(batch_size, source_length, num_heads, -1)
        values = self.value_projection(values).view(batch_size, source_length, num_heads, -1)

        out, attn = self.inner_attention(queries, keys, values, attn_mask, tau=tau, delta=delta)
        out = out.view(batch_size, length, -1)

        return self.out_projection(out), attn


class ReformerLayer(nn.Module):
    def __init__(
        self,
        attention,
        d_model,
        n_heads,
        d_keys=None,
        d_values=None,
        causal=False,
        bucket_size=4,
        n_hashes=4,
    ):
        super().__init__()
        self.bucket_size = bucket_size
        self.attn = LSHSelfAttention(
            dim=d_model, heads=n_heads, bucket_size=bucket_size, n_hashes=n_hashes, causal=causal
        )

    def fit_length(self, queries):
        # inside reformer: assert N % (bucket_size * 2) == 0
        batch_size, num_tokens, channels = queries.shape
        if num_tokens % (self.bucket_size * 2) == 0:
            return queries
        else:
            # fill the time series
            fill_len = (self.bucket_size * 2) - (num_tokens % (self.bucket_size * 2))
            return torch.cat(
                [queries, torch.zeros([batch_size, fill_len, channels]).to(queries.device)], dim=1
            )

    def forward(self, queries, keys, values, attn_mask, tau, delta):
        # in Reformer: defalut queries=keys
        batch_size, num_tokens, channels = queries.shape
        queries = self.attn(self.fit_length(queries))[:, :num_tokens, :]
        return queries, None


class TwoStageAttentionLayer(nn.Module):
    """
    The Two Stage Attention (TSA) Layer
    input/output shape: [batch_size, Data_dim(D), Seg_num(L), d_model]
    """

    def __init__(self, configs, seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.time_attention = AttentionLayer(
            FullAttention(
                False, configs.factor, attention_dropout=configs.dropout, output_attention=False
            ),
            d_model,
            n_heads,
        )
        self.dim_sender = AttentionLayer(
            FullAttention(
                False, configs.factor, attention_dropout=configs.dropout, output_attention=False
            ),
            d_model,
            n_heads,
        )
        self.dim_receiver = AttentionLayer(
            FullAttention(
                False, configs.factor, attention_dropout=configs.dropout, output_attention=False
            ),
            d_model,
            n_heads,
        )
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))

        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        self.MLP1 = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.MLP2 = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # Cross Time Stage: Directly apply MSA to each dimension
        batch = x.shape[0]
        time_in = rearrange(x, "b ts_d seg_num d_model -> (b ts_d) seg_num d_model")
        time_enc, attn = self.time_attention(
            time_in, time_in, time_in, attn_mask=None, tau=None, delta=None
        )
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        # Cross Dimension Stage: use a small set of learnable vectors to aggregate and distribute messages to build the D-to-D connection
        dim_send = rearrange(
            dim_in, "(b ts_d) seg_num d_model -> (b seg_num) ts_d d_model", b=batch
        )
        batch_router = repeat(
            self.router, "seg_num factor d_model -> (repeat seg_num) factor d_model", repeat=batch
        )
        dim_buffer, attn = self.dim_sender(
            batch_router, dim_send, dim_send, attn_mask=None, tau=None, delta=None
        )
        dim_receive, attn = self.dim_receiver(
            dim_send, dim_buffer, dim_buffer, attn_mask=None, tau=None, delta=None
        )
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)

        final_out = rearrange(
            dim_enc, "(b seg_num) ts_d d_model -> b ts_d seg_num d_model", b=batch
        )

        return final_out
