#!/usr/bin/env python3

import os
import re
import csv
import json
import time
import glob
import numpy as np
import torch
from tqdm.auto import tqdm

from dual_encoder import build_default_dual_encoder
from load_dual_encoder import load_vocab, load_model_weights
from embedding_utils import amp_ctx, pad_mol_graph_batch


# ============================================================
# USER SETTINGS
# ============================================================
VOCAB_PATH = "ae_vocab_r0_min3.pkl"
CKPT_PATH = "best_graphTransf1.pth"

MOL_CACHE_DIR = "./molport_ae_chunks"   # input preprocessed chunks
CHUNK_PATTERN = "*.pt"

OUT_DIR = "./mol_embeddings_store_chunked"

EMBED_DIM = 128
BATCH_SIZE = 512
AMP_MODE = "bf16"      # "bf16", "fp16", or "none"
RESUME = True


def list_chunk_files(mol_cache_dir: str, pattern: str = "*.pt"):
    files = sorted(glob.glob(os.path.join(mol_cache_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No chunk files found in {mol_cache_dir} with pattern {pattern}")
    return files


def extract_chunk_id(path: str, fallback_idx: int) -> str:
    """
    Extract chunk number from filename like:
      molport_ae_chunk0003.pt
    """
    base = os.path.basename(path)
    m = re.search(r"chunk(\d+)", base)
    if m:
        return m.group(1)
    return f"{fallback_idx:04d}"


@torch.no_grad()
def embed_one_input_chunk(
    model,
    chunk_path: str,
    out_dir: str,
    pad_id: int,
    embed_dim: int,
    batch_size: int,
    amp: str,
    device: str,
    chunk_id: str,
):
    """
    Read one preprocess chunk, embed it, and save:
      - embeddings_chunkXXXX.npy
      - metadata_chunkXXXX.csv
      - meta_chunkXXXX.json
    """
    d = torch.load(chunk_path, map_location="cpu")

    graphs = d.get("mol_graphs", [])
    smiles = d.get("smiles", [])
    idxs = d.get("idx", [])
    mol_ids = d.get("mol_id", [""] * len(graphs))
    sources = d.get("source_file", [""] * len(graphs))
    chunk_meta_in = d.get("meta", {})

    n_graphs = len(graphs)
    if n_graphs == 0:
        print(f"[chunk {chunk_id}] empty chunk, skipping")
        return None

    emb_out = os.path.join(out_dir, f"embeddings_chunk{chunk_id}.npy")
    csv_out = os.path.join(out_dir, f"metadata_chunk{chunk_id}.csv")
    json_out = os.path.join(out_dir, f"meta_chunk{chunk_id}.json")

    # allocate per-chunk embedding matrix only
    embeddings = np.zeros((n_graphs, embed_dim), dtype=np.float16)

    model.eval()
    write_ptr = 0

    t0 = time.perf_counter()

    for s in range(0, n_graphs, batch_size):
        g_batch = graphs[s:s + batch_size]

        mol_batch = pad_mol_graph_batch(
            g_batch,
            pad_id=pad_id,
            device=device,
        )

        with amp_ctx(amp):
            z_mol = model.encode_mol(mol_batch)  # already L2-normalized

        z = z_mol.detach().cpu().numpy().astype(np.float16)
        n = z.shape[0]

        embeddings[write_ptr:write_ptr + n] = z
        write_ptr += n

    # save embeddings for this chunk
    np.save(emb_out, embeddings)

    # save metadata for this chunk
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_in_chunk", "global_idx", "mol_id", "smiles", "source_file"])
        for i in range(n_graphs):
            writer.writerow([
                i,
                int(idxs[i]) if i < len(idxs) else -1,
                str(mol_ids[i]) if i < len(mol_ids) else "",
                str(smiles[i]) if i < len(smiles) else "",
                str(sources[i]) if i < len(sources) else "",
            ])

    t1 = time.perf_counter()

    chunk_meta_out = {
        "chunk_id": chunk_id,
        "input_chunk_path": chunk_path,
        "embedding_file": emb_out,
        "metadata_csv": csv_out,
        "n_molecules": int(n_graphs),
        "embed_dim": int(embed_dim),
        "dtype": "float16",
        "time_seconds": float(t1 - t0),
        "mol_per_sec": float(n_graphs / max(t1 - t0, 1e-8)),
        "input_meta": chunk_meta_in,
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(chunk_meta_out, f, indent=2)

    print(
        f"[chunk {chunk_id}] saved {n_graphs} embeddings -> {emb_out} | "
        f"{(t1 - t0):.2f}s | {n_graphs / max(t1 - t0, 1e-8):.1f} mol/s"
    )

    return chunk_meta_out


@torch.no_grad()
def build_molecule_embedding_store_chunked(
    model,
    mol_cache_dir: str,
    out_dir: str,
    pad_id: int,
    embed_dim: int,
    batch_size: int = 512,
    amp: str = "bf16",
    device: str = "cuda",
    chunk_pattern: str = "*.pt",
    resume: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)

    files = list_chunk_files(mol_cache_dir, pattern=chunk_pattern)

    manifest_csv = os.path.join(out_dir, "manifest.csv")
    summary_json = os.path.join(out_dir, "summary.json")

    total_chunks = 0
    total_molecules = 0
    total_time = 0.0

    manifest_rows = []

    for i, chunk_path in enumerate(tqdm(files, desc="Embedding chunk files")):
        chunk_id = extract_chunk_id(chunk_path, i)

        emb_out = os.path.join(out_dir, f"embeddings_chunk{chunk_id}.npy")
        csv_out = os.path.join(out_dir, f"metadata_chunk{chunk_id}.csv")
        json_out = os.path.join(out_dir, f"meta_chunk{chunk_id}.json")

        if resume and os.path.exists(emb_out) and os.path.exists(csv_out) and os.path.exists(json_out):
            print(f"[skip] chunk {chunk_id} already embedded")
            with open(json_out, "r", encoding="utf-8") as f:
                meta = json.load(f)
            manifest_rows.append(meta)
            total_chunks += 1
            total_molecules += int(meta.get("n_molecules", 0))
            total_time += float(meta.get("time_seconds", 0.0))
            continue

        meta = embed_one_input_chunk(
            model=model,
            chunk_path=chunk_path,
            out_dir=out_dir,
            pad_id=pad_id,
            embed_dim=embed_dim,
            batch_size=batch_size,
            amp=amp,
            device=device,
            chunk_id=chunk_id,
        )

        if meta is not None:
            manifest_rows.append(meta)
            total_chunks += 1
            total_molecules += int(meta.get("n_molecules", 0))
            total_time += float(meta.get("time_seconds", 0.0))

    # write manifest CSV
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "chunk_id",
            "input_chunk_path",
            "embedding_file",
            "metadata_csv",
            "n_molecules",
            "embed_dim",
            "dtype",
            "time_seconds",
            "mol_per_sec",
        ])
        for meta in manifest_rows:
            writer.writerow([
                meta.get("chunk_id", ""),
                meta.get("input_chunk_path", ""),
                meta.get("embedding_file", ""),
                meta.get("metadata_csv", ""),
                meta.get("n_molecules", 0),
                meta.get("embed_dim", 0),
                meta.get("dtype", ""),
                meta.get("time_seconds", 0.0),
                meta.get("mol_per_sec", 0.0),
            ])

    summary = {
        "n_chunks_processed": total_chunks,
        "n_molecules_total": total_molecules,
        "embed_dim": embed_dim,
        "dtype": "float16",
        "total_time_seconds": total_time,
        "overall_mol_per_sec": total_molecules / max(total_time, 1e-8),
        "manifest_csv": manifest_csv,
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"Processed chunks: {total_chunks}")
    print(f"Total molecules embedded: {total_molecules}")
    print(f"Manifest: {manifest_csv}")
    print(f"Summary: {summary_json}")

    return summary


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    vocab, vocab_size, pad_id = load_vocab(VOCAB_PATH)
    print(f"[vocab] size={vocab_size}, PAD={pad_id}, UNK={vocab.get('UNK')}, CLS={vocab.get('CLS')}")

    model = build_default_dual_encoder(vocab_size=vocab_size, pad_id=pad_id).to(device)
    _ = load_model_weights(model, CKPT_PATH, device=device, strict=False)
    model.eval()
    print("[check] model ready ✓")

    _ = build_molecule_embedding_store_chunked(
        model=model,
        mol_cache_dir=MOL_CACHE_DIR,
        out_dir=OUT_DIR,
        pad_id=pad_id,
        embed_dim=EMBED_DIM,
        batch_size=BATCH_SIZE,
        amp=AMP_MODE,
        device=device,
        chunk_pattern=CHUNK_PATTERN,
        resume=RESUME,
    )


if __name__ == "__main__":
    main()