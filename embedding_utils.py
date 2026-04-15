#!/usr/bin/env python3

import os
import glob
import math
from contextlib import nullcontext

import numpy as np
import torch


def amp_ctx(amp: str):
    amp = str(amp).lower()
    if not torch.cuda.is_available():
        return nullcontext()

    if amp == "fp16":
        return torch.cuda.amp.autocast(dtype=torch.float16)

    if amp == "bf16":
        return torch.cuda.amp.autocast(dtype=torch.bfloat16)

    return nullcontext()


def graph_to_dense_relpos(g):
    """
    Build dense [N, N] relpos matrix from one DGL graph.
    Missing edges stay 0.
    """
    n = g.num_nodes()
    relpos = torch.zeros((n, n), dtype=torch.long)

    src, dst = g.edges()
    rel = g.edata["relpos"].long()

    relpos[src.long(), dst.long()] = rel
    return relpos


def pad_mol_graph_batch(graphs, pad_id: int, device: str):
    """
    Convert a list of DGL mol graphs into:
      {
        "tokens": [B, L],
        "relpos": [B, L, L],
        "mask":   [B, L]
      }
    Each graph must contain:
      - g.ndata["tok"]
      - g.edata["relpos"]
    """
    lengths = [g.num_nodes() for g in graphs]
    B = len(graphs)
    Lmax = max(lengths)

    tokens = torch.full((B, Lmax), int(pad_id), dtype=torch.long)
    mask = torch.zeros((B, Lmax), dtype=torch.long)
    relpos = torch.zeros((B, Lmax, Lmax), dtype=torch.long)

    for i, g in enumerate(graphs):
        n = g.num_nodes()
        tok = g.ndata["tok"].long()
        rp = graph_to_dense_relpos(g)

        tokens[i, :n] = tok
        mask[i, :n] = 1
        relpos[i, :n, :n] = rp

    return {
        "tokens": tokens.to(device),
        "relpos": relpos.to(device),
        "mask": mask.to(device),
    }


def list_chunk_files(mol_cache_dir: str, pattern: str = "*.pt"):
    files = sorted(glob.glob(os.path.join(mol_cache_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No chunk files found in {mol_cache_dir} with pattern {pattern}")
    return files


def count_total_graphs(files):
    total = 0
    for p in files:
        d = torch.load(p, map_location="cpu")
        total += len(d.get("mol_graphs", []))
    return total