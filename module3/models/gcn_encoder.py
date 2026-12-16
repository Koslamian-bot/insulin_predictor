"""
Module 4: Dedicated Graph Convolutional Network (GCN) Encoder.

Decouples the 2-layer GCN spatial message-passing encoder from Module 5's
downstream temporal regression heads (`GCNTemporalModel`), providing:
- Standard Kipf & Welling symmetric-normalized 2-layer GCNConv (15 -> 64 -> 64)
- ReLU activations and optional BatchNorm1d / Dropout matching existing checkpoints
- Variable-sized & batched PyG graph encoding (`node_embeddings [N, 64]`)
- Graph-level pooling (`graph_embedding [B, 64]` via global_mean_pool) and
  chronological step-wise pooling (`step_embeddings [B, 24, 64]`) for Module 5
- Explicit regime tracking distinguishing `randomly_initialized_untrained`,
  `trained`, `frozen`, and `fine_tuned` states without ever reading target `y`.

Edge-Semantics Note:
Standard Kipf & Welling `GCNConv` operates on the scalar-weighted graph adjacency
matrix A + I and does NOT parameterize the 6 categorical `edge_attr` relation types
(`HAS_TIME_WINDOW`, `HAS_OBSERVATION`, `SEQUENTIAL_TEMPORAL`, `CONTEMPORANEOUS`,
`HAS_PATIENT_OBSERVATION`, `OCCURS_IN_TIME_WINDOW`). `edge_attr` is preserved and
audited in graph metadata rather than silently discarded, and edge-type utilization
remains an explicit limitation for future typed-message-passing (R-GCN/GAT) work.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import random
from typing import Any, Dict, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv, global_mean_pool

from module3.data.graph_dataset import extract_node_step_indices

EmbeddingRegime = Literal[
    "randomly_initialized_untrained",
    "trained",
    "frozen",
    "fine_tuned",
]


@dataclass
class GCNEncoderConfig:
    """Configuration for the standalone Module 4 GCN Encoder."""
    in_channels: int = 15
    hidden_dim: int = 64
    out_dim: int = 64
    num_layers: int = 2
    num_steps: int = 24
    dropout: float = 0.2
    use_batch_norm: bool = True
    pooling: Literal["mean", "anchor_mean"] = "mean"
    add_self_loops: bool = True
    normalize: bool = True
    seed: int = 42
    embedding_regime: EmbeddingRegime = "randomly_initialized_untrained"


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GCNEncoder(nn.Module):
    """
    2-Layer Graph Convolutional Network (15 -> 64 -> 64) producing 64-dimensional
    node and graph-level embeddings from Module 3 PyG knowledge graphs.
    """

    supports_edge_attr: bool = False  # Documented Kipf & Welling GCNConv limitation

    def __init__(self, config: Optional[GCNEncoderConfig] = None):
        super().__init__()
        self.config = config or GCNEncoderConfig()
        if self.config.num_layers != 2:
            raise ValueError(
                f"Paper methodology specifies exactly 2 GCN layers; got num_layers={self.config.num_layers}."
            )
        if self.config.out_dim != 64:
            raise ValueError(f"Module 4 requires 64-d embeddings; got out_dim={self.config.out_dim}.")

        _set_deterministic_seed(self.config.seed)

        self.in_channels = self.config.in_channels
        self.hidden_dim = self.config.hidden_dim
        self.out_dim = self.config.out_dim
        self.num_steps = self.config.num_steps
        self.use_batch_norm = self.config.use_batch_norm
        self.pooling = self.config.pooling
        self.embedding_regime: str = self.config.embedding_regime

        self.conv1 = GCNConv(
            self.in_channels,
            self.hidden_dim,
            add_self_loops=self.config.add_self_loops,
            normalize=self.config.normalize,
        )
        self.bn1 = nn.BatchNorm1d(self.hidden_dim) if self.use_batch_norm else nn.Identity()

        self.conv2 = GCNConv(
            self.hidden_dim,
            self.out_dim,
            add_self_loops=self.config.add_self_loops,
            normalize=self.config.normalize,
        )
        self.bn2 = nn.BatchNorm1d(self.out_dim) if self.use_batch_norm else nn.Identity()

        self.dropout = nn.Dropout(self.config.dropout)

    @staticmethod
    def validate_graph_inputs(x: torch.Tensor, edge_index: torch.Tensor, expected_in_channels: int) -> None:
        """Verify input dimensions, finiteness, and edge_index bounds before message passing."""
        if x.ndim != 2 or x.shape[1] != expected_in_channels:
            raise ValueError(
                f"Expected node features shape [N, {expected_in_channels}], got {tuple(x.shape)}."
            )
        if x.shape[0] == 0:
            raise ValueError("Graph contains 0 nodes.")
        if not torch.isfinite(x).all():
            raise ValueError("Input node feature tensor x contains NaN or Inf.")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Expected edge_index shape [2, E], got {tuple(edge_index.shape)}.")
        if edge_index.numel() > 0:
            if int(edge_index.min()) < 0 or int(edge_index.max()) >= x.shape[0]:
                raise ValueError(
                    f"edge_index out of bounds for num_nodes={x.shape[0]}: "
                    f"min={int(edge_index.min())}, max={int(edge_index.max())}"
                )

    def encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Execute 2-layer symmetric-normalized GCN message passing to obtain
        64-dimensional node embeddings `[N_total, 64]`.
        """
        self.validate_graph_inputs(x, edge_index, self.in_channels)

        h = self.conv1(x, edge_index)
        h = self.bn1(h)
        h = F.relu(h)
        h = self.dropout(h)

        h = self.conv2(h, edge_index)
        h = self.bn2(h)
        h = F.relu(h)
        h = self.dropout(h)

        if not torch.isfinite(h).all():
            raise RuntimeError("Non-finite node embeddings produced by GCNEncoder.")
        return h

    def encode_batch(
        self,
        data: Union[Data, Batch],
        return_step_embeddings: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a single `Data` graph or `Batch` of variable-sized graphs.

        Target label `data.y` is NEVER read or referenced by this encoder.

        Returns dictionary:
            - `node_embeddings`: `[N_total, 64]`
            - `graph_embedding`: `[B, 64]` (configured `pooling`: global mean or anchor mean)
            - `mean_embedding`: `[B, 64]` (Paper Eq. 5 global mean over all V_t nodes)
            - `anchor_embedding`: `[B, 64]` (mean over structural Patient+TimeWindow anchors)
            - `step_embeddings` (if `return_step_embeddings`): `[B, num_steps, 64]`
        """
        x = data.x.float()
        edge_index = data.edge_index.long()
        device = x.device

        if hasattr(data, "batch") and data.batch is not None:
            batch_idx = data.batch.long()
            num_graphs = int(data.num_graphs) if hasattr(data, "num_graphs") else int(batch_idx.max().item()) + 1
        else:
            batch_idx = torch.zeros(x.shape[0], dtype=torch.long, device=device)
            num_graphs = 1

        node_emb = self.encode_nodes(x, edge_index)  # [N_total, 64]
        mean_emb = global_mean_pool(node_emb, batch_idx, size=num_graphs)  # [B, 64]

        node_types = getattr(data, "node_types", None)
        if node_types is not None:
            step_indices = extract_node_step_indices(x, node_types.long(), num_steps=self.num_steps)
            anchor_mask = step_indices < 0
            if anchor_mask.any():
                anchor_emb = global_mean_pool(node_emb[anchor_mask], batch_idx[anchor_mask], size=num_graphs)
            else:
                anchor_emb = mean_emb
        else:
            step_indices = None
            anchor_emb = mean_emb

        graph_emb = anchor_emb if self.pooling == "anchor_mean" else mean_emb

        outputs: Dict[str, torch.Tensor] = {
            "node_embeddings": node_emb,
            "graph_embedding": graph_emb,
            "mean_embedding": mean_emb,
            "anchor_embedding": anchor_emb,
        }

        if return_step_embeddings:
            seq_tensor = torch.zeros((num_graphs, self.num_steps, self.out_dim), dtype=torch.float32, device=device)
            if step_indices is not None:
                temp_mask = step_indices >= 0
                if temp_mask.any():
                    counts = torch.zeros((num_graphs, self.num_steps, 1), dtype=torch.float32, device=device)
                    v_graphs = batch_idx[temp_mask]
                    v_steps = step_indices[temp_mask]
                    seq_tensor.index_put_((v_graphs, v_steps), node_emb[temp_mask], accumulate=True)
                    counts.index_put_(
                        (v_graphs, v_steps),
                        torch.ones((v_graphs.shape[0], 1), dtype=torch.float32, device=device),
                        accumulate=True,
                    )
                    seq_tensor = torch.where(counts > 0, seq_tensor / torch.clamp(counts, min=1.0), seq_tensor)
            outputs["step_embeddings"] = seq_tensor

        return outputs

    def forward(self, data: Union[Data, Batch]) -> torch.Tensor:
        """Return 64-dimensional graph-level embedding tensor `[B, 64]`."""
        return self.encode_batch(data, return_step_embeddings=False)["graph_embedding"]

    # ------------------------------------------------------------------
    # Regime & Checkpoint Management
    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze(self) -> None:
        """Freeze encoder weights for fixed feature extraction in Module 5."""
        for p in self.parameters():
            p.requires_grad = False
        self.embedding_regime = "frozen"
        self.config.embedding_regime = "frozen"

    def unfreeze(self, regime: EmbeddingRegime = "fine_tuned") -> None:
        """Enable gradient updates for end-to-end fine-tuning in Module 5."""
        for p in self.parameters():
            p.requires_grad = True
        self.embedding_regime = regime
        self.config.embedding_regime = regime

    def save_checkpoint(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "config": asdict(self.config),
            "embedding_regime": self.embedding_regime,
            "supports_edge_attr": self.supports_edge_attr,
            "total_parameters": self.count_parameters(),
            "trainable_parameters": self.count_trainable_parameters(),
            "metadata": extra_metadata or {},
        }
        torch.save(payload, path)

        cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "encoder_config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {k: v for k, v in payload.items() if k != "state_dict"},
                f,
                indent=2,
            )

    @classmethod
    def from_checkpoint(cls, path: str, map_location: str = "cpu") -> "GCNEncoder":
        if not os.path.exists(path):
            raise FileNotFoundError(f"GCN encoder checkpoint not found: {path}")
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = GCNEncoderConfig(**payload["config"])
        encoder = cls(cfg)
        encoder.load_state_dict(payload["state_dict"])
        encoder.embedding_regime = payload.get("embedding_regime", cfg.embedding_regime)
        if encoder.embedding_regime == "frozen":
            encoder.freeze()
        return encoder
