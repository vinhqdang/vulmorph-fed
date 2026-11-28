"""
Backbone encoders and node-feature modes for the controlled representation study.

Factorises two choices that prior vulnerability-detection work conflates:

  * FEATURE MODE - what each AST node carries:
      lexical    : AST syntax labels + raw source leaf tokens (fit on train projects)
      normalized : AST syntax labels + alpha-renamed user identifiers/literals
                   (VAR1, FUN1, TYPE1, <NUM>, <STR>) retaining C keywords & libc APIs
      op         : engineered semantic operation taxonomy phi_{|T|} (invariant)
      kind       : tree-sitter C grammar node kind kappa (invariant, zero design cost)
      kind_proj9 : rank-9 bottleneck projection of grammar kind (capacity control
                   matching the 9-category rank of phi_8)
      op_kind    : sum of operation taxonomy + grammar kind embeddings

  * BACKBONE - how information propagates across edges: GGNN, GAT, or GIN.

Depth, hidden width, readout, dropout, optimiser, class weighting, and training
budget are held identical across every cell of the factorial grid.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GATConv, GatedGraphConv, GINConv,
                                global_mean_pool, global_max_pool)

FEATURE_MODES = ("lexical", "normalized", "op", "kind", "kind_proj9", "op_kind")
BACKBONES = ("ggnn", "gat", "gin")


class NodeFeatures(nn.Module):
    """Node-feature embedding under one of the FEATURE_MODES."""

    def __init__(self, mode: str, embed_dim: int, vocab_size: int,
                 num_op_types: int, num_kinds: int, proj_rank: int = 9):
        super().__init__()
        assert mode in FEATURE_MODES, f"Unknown mode: {mode}"
        self.mode = mode
        if mode in ("lexical", "normalized"):
            self.emb = nn.Embedding(vocab_size, embed_dim)
        elif mode == "op":
            self.emb = nn.Embedding(num_op_types, embed_dim)
        elif mode == "kind":
            self.emb = nn.Embedding(num_kinds, embed_dim)
        elif mode == "kind_proj9":
            # Rank-9 bottleneck matching |T_8| + 1 = 9 dimensions of `op`
            self.emb = nn.Sequential(
                nn.Embedding(num_kinds, proj_rank),
                nn.Linear(proj_rank, embed_dim, bias=False),
            )
        elif mode == "op_kind":
            self.op_emb = nn.Embedding(num_op_types, embed_dim)
            self.kind_emb = nn.Embedding(num_kinds, embed_dim)

    def forward(self, data):
        if self.mode == "lexical":
            return self.emb(data.x_lex)
        if self.mode == "normalized":
            return self.emb(data.x_norm)
        if self.mode == "op":
            return self.emb(data.x_morph)
        if self.mode in ("kind", "kind_proj9"):
            return self.emb(data.x_kind)
        return self.op_emb(data.x_morph) + self.kind_emb(data.x_kind)


class RepresentationModel(nn.Module):
    """
    Controlled detector = feature mode + GNN backbone + fixed readout/MLP head.
    """

    def __init__(self, feature_mode: str, backbone: str,
                 vocab_size: int, num_op_types: int, num_kinds: int,
                 embed_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        assert backbone in BACKBONES, backbone
        self.feature_mode = feature_mode
        self.backbone_name = backbone
        self.num_layers = num_layers

        self.features = NodeFeatures(feature_mode, embed_dim, vocab_size,
                                     num_op_types, num_kinds)
        self.input_proj = nn.Linear(embed_dim, hidden_dim)

        if backbone == "ggnn":
            self.backbone = GatedGraphConv(out_channels=hidden_dim,
                                           num_layers=num_layers)
        elif backbone == "gat":
            self.layers = nn.ModuleList(
                [GATConv(hidden_dim, hidden_dim, heads=1)
                 for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([
                GINConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                      nn.ReLU(),
                                      nn.Linear(hidden_dim, hidden_dim)))
                for _ in range(num_layers)])

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def _mean_max_pool(h: torch.Tensor, batch: torch.Tensor):
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        idx = batch.unsqueeze(-1).expand_as(h)
        h_sum = h.new_zeros((num_graphs, h.size(-1))).scatter_add_(0, idx, h)
        ones = h.new_ones((batch.size(0), 1))
        cnt = h.new_zeros((num_graphs, 1)).scatter_add_(
            0, batch.unsqueeze(-1), ones).clamp_(min=1.0)
        h_mean = h_sum / cnt
        h_max = h.new_full((num_graphs, h.size(-1)), float("-inf")).scatter_reduce_(
            0, idx, h, reduce="amax", include_self=False)
        return h_mean, h_max

    def forward(self, data, prototypes: Optional[torch.Tensor] = None):
        x = self.input_proj(self.features(data))
        if self.backbone_name == "ggnn":
            h = self.backbone(x, data.edge_index)
        else:
            h = x
            for layer in self.layers:
                h = F.relu(layer(h, data.edge_index))
        h_mean, h_max = self._mean_max_pool(h, data.batch)
        logits = self.head(torch.cat([h_mean, h_max], dim=-1))
        return logits, h_mean, None
