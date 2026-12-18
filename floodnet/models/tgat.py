"""TGAT (Xu et al., ICLR 2020) for segment flood forecasting, plus the shared prediction head.

Nodes are road intersections; temporal interactions are observed segment flood/reopen events carrying rainfall
context. A segment (u, v) is scored at time t from TGAT embeddings z_u(t), z_v(t), its static features, rainfall
up to t, and its last observed state.
"""
import math

import numpy as np
import torch
import torch.nn as nn


class TimeEncode(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(1, dim)
        with torch.no_grad():
            self.w.weight.copy_(torch.from_numpy(1 / 10 ** np.linspace(0, 9, dim, dtype=np.float32)).view(dim, 1))
            self.w.bias.zero_()

    def forward(self, dt):
        return torch.cos(self.w(dt.unsqueeze(-1)))


class TemporalAttnLayer(nn.Module):
    def __init__(self, d, d_edge, d_time, heads=2, dropout=0.1):
        super().__init__()
        self.q = nn.Linear(d + d_time, d)
        self.kv = nn.Linear(d + d_edge + d_time, d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.merge = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h_self, h_nbr, e_feat, t_enc_self, t_enc_nbr, mask):
        q = self.q(torch.cat([h_self, t_enc_self], -1)).unsqueeze(1)
        kv = self.kv(torch.cat([h_nbr, e_feat, t_enc_nbr], -1))
        empty = ~mask.any(1)
        pad = ~mask
        pad[empty, 0] = False  # avoid NaN for nodes without history; output is zeroed below
        out, w = self.attn(q, kv, kv, key_padding_mask=pad)
        out = out.squeeze(1).masked_fill(empty.unsqueeze(1), 0.0)
        return self.norm(h_self + self.merge(torch.cat([out, h_self], -1)))


class TGAT(nn.Module):
    def __init__(self, node_feat, event_feat, finder, d=64, d_time=32, layers=2, k=10, heads=2, dropout=0.1):
        super().__init__()
        self.register_buffer("node_feat", torch.from_numpy(node_feat))
        self.register_buffer("event_feat", torch.from_numpy(event_feat))
        self.finder, self.k, self.L = finder, k, layers
        self.inp = nn.Linear(node_feat.shape[1], d)
        self.time = TimeEncode(d_time)
        self.layers = nn.ModuleList(
            [TemporalAttnLayer(d, event_feat.shape[1], d_time, heads, dropout) for _ in range(layers)])
        self.out_dim = d

    def embed(self, nodes, times, l=None):
        l = self.L if l is None else l
        dev = self.node_feat.device
        nodes_t = torch.as_tensor(nodes, device=dev, dtype=torch.long)
        if l == 0:
            return self.inp(self.node_feat[nodes_t])
        nbr, nt, eidx, mask = self.finder.get(nodes, times, self.k)
        B, K = nbr.shape
        h_self = self.embed(nodes, times, l - 1)
        h_nbr = self.embed(nbr.reshape(-1), nt.reshape(-1), l - 1).view(B, K, -1)
        dt = torch.as_tensor(np.asarray(times, dtype=np.float32)[:, None] - nt.astype(np.float32), device=dev)
        e = self.event_feat[torch.as_tensor(eidx, device=dev, dtype=torch.long)]
        m = torch.as_tensor(mask, device=dev)
        t_self = self.time(torch.zeros(B, device=dev))
        return self.layers[l - 1](h_self, h_nbr, e, t_self, self.time(dt), m)

    def forward(self, u, v, t):
        nodes = np.r_[u, v]
        z = self.embed(nodes, np.r_[t, t])
        return z[: len(u)], z[len(u):]


class SAGE(nn.Module):
    """Static GraphSAGE-mean over the road graph (no temporal history): the 'static GNN' baseline."""

    def __init__(self, node_feat, seg_u, seg_v, d=64, layers=2, dropout=0.1):
        super().__init__()
        n = node_feat.shape[0]
        src = np.r_[seg_u, seg_v]
        dst = np.r_[seg_v, seg_u]
        deg = np.bincount(dst, minlength=n).clip(min=1)
        idx = torch.from_numpy(np.vstack([dst, src])).long()
        val = torch.from_numpy(1.0 / deg[dst]).float()
        self.register_buffer("A", torch.sparse_coo_tensor(idx, val, (n, n)).coalesce(), persistent=False)
        self.register_buffer("x", torch.from_numpy(node_feat))
        self.inp = nn.Linear(node_feat.shape[1], d)
        self.lins = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.out_dim = d

    def forward(self, u, v, t):
        h = self.inp(self.x)
        for lin in self.lins:
            h = torch.relu(lin(torch.cat([h, torch.sparse.mm(self.A, h)], -1)))
            h = self.drop(h)
        dev = h.device
        return h[torch.as_tensor(u, device=dev)], h[torch.as_tensor(v, device=dev)]


class Concat(nn.Module):
    """TGAT (temporal event neighbourhood) + GraphSAGE (static spatial neighbourhood) side by side."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b
        self.out_dim = a.out_dim + b.out_dim

    def forward(self, u, v, t):
        au, av = self.a(u, v, t)
        bu, bv = self.b(u, v, t)
        return torch.cat([au, bu], -1), torch.cat([av, bv], -1)


class NoGraph(nn.Module):
    """No graph at all: the head sees only the segment's own features (MLP baseline)."""
    out_dim = 0

    def forward(self, u, v, t):
        return None, None


class SegmentClassifier(nn.Module):
    """Shared head: [z_u + z_v, |z_u - z_v|, segment static, rain(t), last observed state, time since event]."""

    def __init__(self, encoder, d_edge, d_rain, hidden=64, dropout=0.1):
        super().__init__()
        self.enc = encoder
        d = 2 * encoder.out_dim + d_edge + d_rain + 3
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, u, v, t, x_edge):
        zu, zv = self.enc(u, v, t)
        parts = [x_edge] if zu is None else [zu + zv, (zu - zv).abs(), x_edge]
        return self.mlp(torch.cat(parts, -1)).squeeze(-1)
