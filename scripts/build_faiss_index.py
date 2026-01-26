from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import faiss


DATA_DIR = Path("data/image_hf")
PROC_DIR = DATA_DIR / "processed"

EMB_PATH = PROC_DIR / "image_embeddings.parquet"
INDEX_PATH = PROC_DIR / "faiss.index"
META_PATH = PROC_DIR / "faiss_meta.parquet"


def load_embeddings() -> pd.DataFrame:
    if not EMB_PATH.exists():
        raise FileNotFoundError(f"Missing embeddings: {EMB_PATH}")
    df = pd.read_parquet(EMB_PATH)

    required = {"product_id", "embedding"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"image_embeddings.parquet missing columns: {missing}")

    return df.reset_index(drop=True)


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine if vectors are normalized
    index.add(vectors)
    return index


def query_similar(
    index: faiss.Index,
    vectors: np.ndarray,
    product_ids: List[int],
    query_pid: int,
    k: int = 10,
) -> List[int]:
    id_to_idx = {pid: i for i, pid in enumerate(product_ids)}
    if query_pid not in id_to_idx:
        raise ValueError(f"product_id not found: {query_pid}")

    q_idx = id_to_idx[query_pid]
    q_vec = vectors[q_idx].reshape(1, -1)

    scores, idxs = index.search(q_vec, k + 1)

    # remove self
    neighbors = [product_ids[i] for i in idxs[0] if i != q_idx][:k]
    return neighbors


def main():
    print("Loading embeddings...")
    df = load_embeddings()

    product_ids = df["product_id"].astype(int).tolist()
    X = np.vstack(df["embedding"].values).astype("float32")

    print(f"rows={len(X)}, dim={X.shape[1]}")

    print("Building FAISS index (IndexFlatIP)...")
    index = build_faiss_index(X)

    # Save index + metadata
    faiss.write_index(index, str(INDEX_PATH))
    df[["product_id"]].to_parquet(META_PATH, index=False)

    print(f"Index saved: {INDEX_PATH}")
    print(f"Meta saved:  {META_PATH}")

    # ---- Test query ----
    query_pid = product_ids[0]  # change to test other products
    k = 10

    similar_ids = query_similar(index, X, product_ids, query_pid, k=k)

    print(f"Query product_id={query_pid}")
    print("Top similar product_ids:")
    for pid in similar_ids:
        print(pid)


if __name__ == "__main__":
    main()
