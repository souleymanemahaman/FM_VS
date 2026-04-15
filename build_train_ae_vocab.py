#!/usr/bin/env python3

import os
import pickle
from collections import Counter
from typing import Iterable, Dict, List, Optional
from joblib import Parallel, delayed

from rdkit import Chem
from rdkit.Chem import AllChem


# ---------------------- optional: keep internal threads low ----------------------
def set_low_threads_env(max_threads: str = "1"):
    for k in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RDKIT_NUM_THREADS",
    ]:
        os.environ.setdefault(k, str(max_threads))


# Uncomment this if you see CPU oversubscription
# set_low_threads_env("1")


# ---------------------- input settings ----------------------
SMILES_FILE = "smiles_part1.txt"
MAX_SMILES = 950_000

RADIUS = 0
USE_FEATURES = False
N_JOBS = 12
CHUNK_SIZE = 50_000
CANONICALIZE = True

MIN_COUNT = 3
MAX_SIZE = 250_000

OUTPUT_PKL = "vocab/ae_vocab_r0_min3.pkl"


# ---------------------- load smiles ----------------------
def load_smiles_from_file(smiles_file: str, max_smiles: Optional[int] = None) -> List[str]:
    smiles = []
    with open(smiles_file, "r") as f:
        for line in f:
            smi = line.strip()
            if not smi:
                continue
            smiles.append(smi)
            if max_smiles is not None and len(smiles) >= max_smiles:
                break
    return smiles


# ---------------------- atom-environment extraction ----------------------
def _canon_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def ae_ids_from_smiles(
    smiles: str,
    radius: int = 0,
    useFeatures: bool = False
) -> List[int]:
    """
    Return list of atom-environment identifiers (Morgan bit IDs)
    for atom environments at exactly the given radius.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    info = {}
    AllChem.GetMorganFingerprint(
        mol,
        radius,
        bitInfo=info,
        includeRedundantEnvironments=True,
        useFeatures=useFeatures,
    )

    ids = []
    for bit_id, occurrences in info.items():
        for atom_idx, r in occurrences:
            if r == radius:
                ids.append(bit_id)
    return ids


# ---------------------- streaming + joblib builder ----------------------
def build_vocab_joblib(
    smiles_iter: Iterable[str],
    radius: int = 0,
    useFeatures: bool = False,
    n_jobs: int = 8,
    chunk_size: int = 50_000,
    canonicalize: bool = True,
) -> Counter:
    """
    Stream over SMILES, count AE IDs with joblib.
    Returns Counter {ae_id: count}.
    """
    counter = Counter()
    buf: List[str] = []

    def process_chunk(chunk_smis: List[str]) -> Counter:
        parts = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            batch_size=256,
            prefer="processes",
        )(
            delayed(ae_ids_from_smiles)(s, radius, useFeatures)
            for s in chunk_smis
        )

        c = Counter()
        for ids in parts:
            c.update(ids)
        return c

    for smi in smiles_iter:
        if canonicalize:
            smi = _canon_smiles(smi)
            if smi is None:
                continue

        buf.append(smi)

        if len(buf) >= chunk_size:
            counter.update(process_chunk(buf))
            buf.clear()

    if buf:
        counter.update(process_chunk(buf))

    return counter


# ---------------------- finalize + save/load ----------------------
def finalize_dictionary(
    counts: Counter,
    min_count: int = 1,
    max_size: Optional[int] = None,
    add_special_tokens: bool = True,
) -> Dict:
    """
    Turn Counter -> dictionary mapping AE id -> token index.
    Layout:
      {"UNK": 0, "CLS": 1, <int_id>: <token_id>, ..., "meta": {...}}
    """
    items = [(k, v) for k, v in counts.items() if v >= min_count]
    items.sort(key=lambda kv: (-kv[1], kv[0]))

    if max_size is not None:
        items = items[:max_size]

    dictionary = {}
    next_id = 0

    if add_special_tokens:
        dictionary["UNK"] = next_id
        next_id += 1
        dictionary["CLS"] = next_id
        next_id += 1

    for k, _ in items:
        dictionary[int(k)] = next_id
        next_id += 1

    dictionary["meta"] = {
        "n_raw_unique": len(counts),
        "n_kept": len(items),
        "min_count": min_count,
        "max_size": max_size,
    }

    return dictionary


def save_dictionary_pkl(dictionary: Dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dictionary, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_dictionary_pkl(path: str) -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------- main ----------------------
def main():
    print(f"[load] reading SMILES from: {SMILES_FILE}")
    filtered_smiles_list = load_smiles_from_file(SMILES_FILE, max_smiles=MAX_SMILES)
    print(f"[load] loaded {len(filtered_smiles_list):,} SMILES")

    counts = build_vocab_joblib(
        smiles_iter=filtered_smiles_list,
        radius=RADIUS,
        useFeatures=USE_FEATURES,
        n_jobs=N_JOBS,
        chunk_size=CHUNK_SIZE,
        canonicalize=CANONICALIZE,
    )

    print(f"[vocab] raw unique AE ids: {len(counts):,}")

    dictionary = finalize_dictionary(
        counts,
        min_count=MIN_COUNT,
        max_size=MAX_SIZE,
    )

    print(
        f"[vocab] kept {dictionary['meta']['n_kept']:,} tokens "
        f"(+ UNK/CLS), meta={dictionary['meta']}"
    )

    save_dictionary_pkl(dictionary, OUTPUT_PKL)
    print(f"[saved] {OUTPUT_PKL}")


if __name__ == "__main__":
    main()