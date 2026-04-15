#!/usr/bin/env python3

import torch
import torch.nn as nn
import dgl

from model_components import PPTransformerEncoder, MolDebertaEncoder


class DualEncoder(nn.Module):
    def __init__(
        self,
        # PP encoder
        pp_node_in: int = 6,
        pp_d_model: int = 128,
        pp_n_heads: int = 8,
        pp_n_layers: int = 4,
        pp_dropout: float = 0.15,
        pp_rbf_dmax: float = 20.0,
        pp_n_rbf: int = 32,

        # Mol encoder
        vocab_size: int = 50_000,
        pad_id: int = 0,
        hidden_size: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        ffn_hidden: int = 512,
        trans_dropout: float = 0.1,
        num_relpos: int = 16,
        use_cls_token: bool = False,

        # shared embedding
        embed_dim: int = 256,

        # kept only so checkpoint structure stays close
        temperature: float = 0.07,
    ):
        super().__init__()

        self.pp_enc = PPTransformerEncoder(
            node_in_dim=pp_node_in,
            d_model=pp_d_model,
            n_heads=pp_n_heads,
            n_layers=pp_n_layers,
            dropout=pp_dropout,
            embed_dim=embed_dim,
            l2norm=True,
            rbf_dmax=pp_rbf_dmax,
            n_rbf=pp_n_rbf,
        )

        self.mol_enc = MolDebertaEncoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            hidden_size=hidden_size,
            num_layers=n_layers,
            num_heads=n_heads,
            intermediate_size=ffn_hidden,
            dropout=trans_dropout,
            max_relative_positions=num_relpos,
            position_buckets=0,
            use_cls_token=use_cls_token,
            embed_dim=embed_dim,
            l2norm=True,
        )

        # kept for checkpoint compatibility
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(1.0 / temperature)))
        self._logit_scale_is_log = True

    def encode_pp(self, pp_graph: dgl.DGLGraph) -> torch.Tensor:
        return self.pp_enc(pp_graph)

    def encode_mol(self, mol_batch):
        return self.mol_enc(mol_batch)

    def forward(self, pp_graph, mol_batch):
        z_pp = self.encode_pp(pp_graph)
        z_mol = self.encode_mol(mol_batch)
        return z_pp, z_mol


def build_default_dual_encoder(vocab_size: int, pad_id: int) -> DualEncoder:
    """
    Uses the same hyperparameters you showed in your notebook.
    """
    model = DualEncoder(
        # PP
        pp_node_in=6,
        pp_d_model=128,
        pp_n_heads=8,
        pp_n_layers=2,
        pp_dropout=0.2,
        pp_rbf_dmax=14.0,
        pp_n_rbf=16,

        # Mol
        vocab_size=vocab_size,
        pad_id=pad_id,
        hidden_size=128,
        n_heads=8,
        n_layers=4,
        ffn_hidden=256,
        trans_dropout=0.15,
        num_relpos=16,
        use_cls_token=False,

        # shared
        embed_dim=128,
        temperature=0.07,
    )
    return model