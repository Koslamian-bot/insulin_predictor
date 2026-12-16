"""
Module 5: Graph-Temporal Sequence Architectures, Tabular-Graph Fusion & Bolus Regression.

Implements the six benchmarked configurations (B1-B3 baselines and P1-P3 graph-temporal):
- B1: LSTM (15-d PyG step sequence -> LSTM -> MLP + Softplus)
- B2: GRU (15-d PyG step sequence -> GRU -> MLP + Softplus)
- B3: BiLSTM (15-d PyG step sequence -> BiLSTM -> MLP + Softplus)
- P1: GCN+LSTM (Module 4 GCNEncoder trained end-to-end -> step & global 64-d -> LSTM -> MLP + Softplus)
- P2: GCN+GRU (Module 4 GCNEncoder trained end-to-end -> step & global 64-d -> GRU -> MLP + Softplus)
- P3: GCN+BiLSTM (Module 4 GCNEncoder trained end-to-end -> step & global 64-d -> BiLSTM -> MLP + Softplus)

Also supports explicit paper Eq. (6) step-wise tabular+graph fusion:
    x_fused_t = [x_tab_t || z_t] in R^(D_tab + 64)
giving exact 152-dimensional fused vectors when D_tab = 88 (paper specification) or
144-dimensional fused vectors when paired with the 80 corrected Module 1 causal inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from module3.data.graph_dataset import extract_temporal_sequence_from_batch
from module3.models.base import BaseModel
from module3.models.gcn_encoder import GCNEncoder, GCNEncoderConfig


@dataclass
class Module5ModelConfig:
    """Hyperparameters matching ieee paper/main.tex Sec. 4.3-4.4."""
    model_type: str = "gcn_gru"  # "lstm", "gru", "bilstm", "gcn_lstm", "gcn_gru", "gcn_bilstm"
    node_in_channels: int = 15
    num_steps: int = 24
    gcn_hidden_dim: int = 64
    gcn_out_dim: int = 64
    temporal_hidden_dim: int = 64
    num_temporal_layers: int = 1
    dropout: float = 0.2
    head_hidden_dim: int = 32
    tabular_dim: int = 0         # Optional tabular feature dim (e.g. 88 -> 88+64=152 fused)
    use_batch_norm: bool = True
    seed: int = 42


def _make_rnn(
    rnn_kind: str,
    input_size: int,
    hidden_size: int,
    num_layers: int,
    bidirectional: bool,
    dropout: float,
) -> nn.Module:
    layer_dropout = dropout if num_layers > 1 else 0.0
    if rnn_kind == "gru":
        return nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=layer_dropout,
        )
    return nn.LSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=bidirectional,
        dropout=layer_dropout,
    )


class RecurrentSequenceBaseline(BaseModel):
    """
    Purely temporal baseline regressor (B1: LSTM, B2: GRU, B3: BiLSTM)
    consuming the 24-step sequence `[B, 24, 15]` extracted from Module 3 PyG graphs.
    """

    def __init__(self, config: Module5ModelConfig):
        super().__init__()
        self.config = config
        mtype = config.model_type.lower()
        self.rnn_kind = "gru" if "gru" in mtype else "lstm"
        self.bidirectional = "bi" in mtype
        in_dim = config.tabular_dim if config.tabular_dim > 0 else config.node_in_channels

        self.input_proj = nn.Linear(in_dim, config.temporal_hidden_dim)
        self.rnn = _make_rnn(
            rnn_kind=self.rnn_kind,
            input_size=config.temporal_hidden_dim,
            hidden_size=config.temporal_hidden_dim,
            num_layers=config.num_temporal_layers,
            bidirectional=self.bidirectional,
            dropout=config.dropout,
        )
        rnn_out_dim = config.temporal_hidden_dim * (2 if self.bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(rnn_out_dim, config.head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.head_hidden_dim, 1),
            nn.Softplus(beta=1.0),
        )

    def forward(self, batch_or_seq: Union[Batch, Data, torch.Tensor]) -> torch.Tensor:
        if isinstance(batch_or_seq, torch.Tensor):
            x_seq = batch_or_seq.float()
        else:
            x_seq, _ = extract_temporal_sequence_from_batch(batch_or_seq, num_steps=self.config.num_steps)

        h = F.relu(self.input_proj(x_seq))
        out_seq, _ = self.rnn(h)
        h_last = out_seq[:, -1, :]
        return self.head(h_last).squeeze(-1)


class GraphTemporalFusionModel(BaseModel):
    """
    Module 5 Graph-Temporal Bolus Prediction Model (P1: GCN+LSTM, P2: GCN+GRU, P3: GCN+BiLSTM).
    """

    def __init__(
        self,
        config: Module5ModelConfig,
        gcn_encoder: Optional[GCNEncoder] = None,
    ):
        super().__init__()
        self.config = config
        mtype = config.model_type.lower()
        self.rnn_kind = "gru" if "gru" in mtype else "lstm"
        self.bidirectional = "bi" in mtype

        if gcn_encoder is not None:
            self.gcn_encoder = gcn_encoder
        else:
            enc_cfg = GCNEncoderConfig(
                in_channels=config.node_in_channels,
                hidden_dim=config.gcn_hidden_dim,
                out_dim=config.gcn_out_dim,
                num_layers=2,
                num_steps=config.num_steps,
                dropout=config.dropout,
                use_batch_norm=config.use_batch_norm,
                pooling="mean",
                seed=config.seed,
                embedding_regime="fine_tuned",
            )
            self.gcn_encoder = GCNEncoder(enc_cfg)

        self.gcn_encoder.unfreeze(regime="fine_tuned")

        self.fused_seq_dim = (
            config.tabular_dim + config.gcn_out_dim
            if config.tabular_dim > 0
            else config.gcn_out_dim
        )

        self.rnn = _make_rnn(
            rnn_kind=self.rnn_kind,
            input_size=self.fused_seq_dim,
            hidden_size=config.temporal_hidden_dim,
            num_layers=config.num_temporal_layers,
            bidirectional=self.bidirectional,
            dropout=config.dropout,
        )
        rnn_out_dim = config.temporal_hidden_dim * (2 if self.bidirectional else 1)

        self.fusion_head_in_dim = rnn_out_dim + config.gcn_out_dim
        self.head = nn.Sequential(
            nn.Linear(self.fusion_head_in_dim, config.head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.head_hidden_dim, 1),
            nn.Softplus(beta=1.0),
        )

    def forward_with_intermediates(
        self,
        batch: Union[Batch, Data],
        x_tabular: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass exposing intermediate graph embeddings, fused tensors, and dosage output."""
        enc = self.gcn_encoder.encode_batch(batch, return_step_embeddings=True)
        graph_emb = enc["graph_embedding"]     # z_t: [B, 64]
        step_emb = enc["step_embeddings"]      # [B, 24, 64]

        if x_tabular is not None:
            if self.config.tabular_dim <= 0 or x_tabular.shape[-1] != self.config.tabular_dim:
                raise ValueError(
                    f"Tabular feature dim mismatch: expected {self.config.tabular_dim}, got {x_tabular.shape[-1]}"
                )
            z_broadcast = graph_emb.unsqueeze(1).expand(-1, step_emb.shape[1], -1)
            rnn_input = torch.cat([x_tabular.float(), z_broadcast], dim=-1)
        else:
            rnn_input = step_emb

        out_seq, _ = self.rnn(rnn_input)
        h_last = out_seq[:, -1, :]

        fused_head_vec = torch.cat([h_last, graph_emb], dim=-1)
        y_pred = self.head(fused_head_vec).squeeze(-1)

        return {
            "y_pred": y_pred,
            "graph_embedding": graph_emb,
            "step_embeddings": step_emb,
            "rnn_input": rnn_input,
            "fused_head_vec": fused_head_vec,
        }

    def forward(
        self,
        batch: Union[Batch, Data],
        x_tabular: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_with_intermediates(batch, x_tabular=x_tabular)["y_pred"]


def build_module5_model(
    config: Module5ModelConfig,
    gcn_checkpoint_path: Optional[str] = None,
) -> BaseModel:
    """Instantiate one of the 6 Module 5 models (3 baselines, 3 GCN-temporal)."""
    mtype = config.model_type.lower()
    if mtype in ("lstm", "gru", "bilstm"):
        return RecurrentSequenceBaseline(config)
    if mtype in ("gcn_lstm", "gcn_gru", "gcn_bilstm"):
        encoder = (
            GCNEncoder.from_checkpoint(gcn_checkpoint_path)
            if gcn_checkpoint_path is not None
            else None
        )
        return GraphTemporalFusionModel(config, gcn_encoder=encoder)
    raise ValueError(f"Unsupported Module 5 model_type: {config.model_type}")
