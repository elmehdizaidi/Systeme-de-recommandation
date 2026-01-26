from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from sklearn.neighbors import NearestNeighbors


# ===================== PATHS =====================

IMAGE_DIR = Path("data/image_hf/processed")
CATALOG_PATH = IMAGE_DIR / "catalog.parquet"
EMB_PATH = IMAGE_DIR / "image_embeddings.parquet"

INSTACART_DIR = Path("data/processed")
TRAIN_PATH = INSTACART_DIR / "interactions_train.parquet"
NEIGH_PATH = INSTACART_DIR / "item_neighbors.parquet"
PRODUCTS_PATH = INSTACART_DIR / "products.parquet"  # optional

app = FastAPI(title="Recommender API", version="1.0")


# ===================== IN-MEMORY =====================
# Image recommender
_df: Optional[pd.DataFrame] = None
_nn: Optional[NearestNeighbors] = None
_X: Optional[np.ndarray] = None
_product_ids: Optional[List[int]] = None
_idx_by_pid: Optional[Dict[int, int]] = None
_pid_to_type: Dict[int, str] = {}
_pid_to_name: Dict[int, str] = {}
_pid_to_image_path: Dict[int, str] = {}
_pid_to_image_url: Dict[int, str] = {}

# Instacart recommender
_train_df: Optional[pd.DataFrame] = None
_pop_rank: Optional[List[int]] = None
_item_neighbors: Optional[Dict[int, List[tuple[int, float]]]] = None
_pid_to_product_name: Dict[int, str] = {}


# ===================== IMAGE RECO =====================

def _neighbors_pool(nn: NearestNeighbors, X: np.ndarray, q_idx: int, pool: int) -> List[int]:
    _, indices = nn.kneighbors(X[q_idx].reshape(1, -1), n_neighbors=pool + 1)
    return [i for i in indices[0].tolist() if i != q_idx][:pool]


def _recommend_filtered(query_pid: int, k: int, pool: int, filter_type: bool) -> List[int]:
    if query_pid not in _idx_by_pid:
        raise ValueError("product_id not found")

    q_idx = _idx_by_pid[query_pid]
    pool = max(pool, k)

    pool_idxs = _neighbors_pool(_nn, _X, q_idx, pool=pool)
    pool_pids = [_product_ids[i] for i in pool_idxs]

    if not filter_type:
        return pool_pids[:k]

    q_type = _pid_to_type.get(query_pid)
    if not q_type:
        return pool_pids[:k]

    same = [pid for pid in pool_pids if _pid_to_type.get(pid) == q_type]
    other = [pid for pid in pool_pids if _pid_to_type.get(pid) != q_type]

    rec = same[:k]
    if len(rec) < k:
        rec.extend(other[: (k - len(rec))])
    return rec[:k]


# ===================== USER RECO =====================

def _recommend_user_item_item_reordered(
    user_id: int,
    k: int = 10,
    beta: float = 1.5,
    pop_fill_cap: int = 2000,
) -> List[int]:
    user_hist = _train_df[_train_df["user_id"] == user_id]
    if user_hist.empty:
        return _pop_rank[:k]

    seen = set(user_hist["product_id"].astype("int64"))
    rr = user_hist.groupby("product_id")["reordered"].mean().to_dict()

    scores = defaultdict(float)
    for pid in seen:
        for nid, s in _item_neighbors.get(int(pid), []):
            if nid in seen:
                scores[nid] += beta * s * (0.5 + rr.get(nid, 0.0))
            else:
                scores[nid] += s

    for pid in _pop_rank[:pop_fill_cap]:
        scores[int(pid)] += 0.02

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    rec, used = [], set()
    for pid, _ in ranked:
        if pid not in used:
            rec.append(pid)
            used.add(pid)
        if len(rec) >= k:
            break

    if len(rec) < k:
        for pid in _pop_rank:
            if pid not in used:
                rec.append(pid)
            if len(rec) >= k:
                break

    return rec[:k]


# ===================== STARTUP =====================

@app.on_event("startup")
def load_artifacts() -> None:
    global _df, _nn, _X, _product_ids, _idx_by_pid
    global _pid_to_type, _pid_to_name, _pid_to_image_path, _pid_to_image_url
    global _train_df, _pop_rank, _item_neighbors, _pid_to_product_name

    # ---- Catalog (source of truth) ----
    catalog = pd.read_parquet(CATALOG_PATH)
    catalog["product_id"] = catalog["product_id"].astype(int)

    if "image_path" in catalog.columns:
        catalog["image_path"] = catalog["image_path"].fillna("").astype(str)
        _pid_to_image_path = dict(zip(catalog["product_id"], catalog["image_path"]))
    else:
        _pid_to_image_path = {}

    if "image_url" in catalog.columns:
        catalog["image_url"] = catalog["image_url"].fillna("").astype(str)
        _pid_to_image_url = dict(zip(catalog["product_id"], catalog["image_url"]))

    _pid_to_type = dict(zip(catalog["product_id"], catalog["articleType"]))
    _pid_to_name = dict(zip(catalog["product_id"], catalog["productDisplayName"]))

    # ---- Embeddings ----
    emb = pd.read_parquet(EMB_PATH)
    emb["product_id"] = emb["product_id"].astype(int)

    df = emb.merge(
        catalog[["product_id", "articleType", "productDisplayName"]],
        on="product_id",
        how="inner",
    )

    _df = df
    _product_ids = df["product_id"].tolist()
    _idx_by_pid = {pid: i for i, pid in enumerate(_product_ids)}
    _X = np.vstack(df["embedding"].values).astype("float32")

    _nn = NearestNeighbors(metric="cosine")
    _nn.fit(_X)

    # ---- Instacart (optional) ----
    if TRAIN_PATH.exists() and NEIGH_PATH.exists():
        _train_df = pd.read_parquet(TRAIN_PATH)
        _train_df["user_id"] = _train_df["user_id"].astype(int)
        _train_df["product_id"] = _train_df["product_id"].astype(int)
        _train_df["reordered"] = _train_df["reordered"].astype(int)

        _pop_rank = _train_df["product_id"].value_counts().index.tolist()

        neigh_df = pd.read_parquet(NEIGH_PATH)
        _item_neighbors = defaultdict(list)
        for pid, nid, s in neigh_df.itertuples(index=False):
            _item_neighbors[int(pid)].append((int(nid), float(s)))

        if PRODUCTS_PATH.exists():
            prod = pd.read_parquet(PRODUCTS_PATH)
            _pid_to_product_name = dict(zip(prod["product_id"], prod["product_name"]))


# ===================== ROUTES =====================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "image_rows": 0 if _df is None else len(_df),
        "instacart_loaded": _train_df is not None,
    }


@app.get("/similar-products")
def similar_products(
    product_id: int = Query(...),
    k: int = Query(10, ge=1, le=50),
    pool: int = Query(200, ge=10, le=5000),
    filter_type: bool = Query(True),
):
    rec_ids = _recommend_filtered(product_id, k, pool, filter_type)

    query = {
        "product_id": product_id,
        "articleType": _pid_to_type.get(product_id),
        "name": _pid_to_name.get(product_id),
        "image_path": _pid_to_image_path.get(product_id),
        "image_url": _pid_to_image_url.get(product_id),
    }

    recs = [
        {
            "product_id": pid,
            "articleType": _pid_to_type.get(pid),
            "name": _pid_to_name.get(pid),
            "image_path": _pid_to_image_path.get(pid),
            "image_url": _pid_to_image_url.get(pid),
        }
        for pid in rec_ids
    ]

    return {"query": query, "recommendations": recs}


@app.get("/image/{product_id}")
def get_image(product_id: int):
    path = _pid_to_image_path.get(product_id)
    if not path:
        raise HTTPException(status_code=404, detail="No image_path for this product_id")

    file = Path(path)
    if not file.exists():
        raise HTTPException(status_code=404, detail="Local image file not found")

    return FileResponse(file)


@app.get("/recommend-user")
def recommend_user(
    user_id: int = Query(...),
    k: int = Query(10, ge=1, le=50),
    beta: float = Query(1.5, ge=0.0, le=5.0),
):
    rec_ids = _recommend_user_item_item_reordered(user_id, k, beta)
    history = (
        _train_df[_train_df["user_id"] == user_id][["product_id"]]
        .drop_duplicates()
        .head(50)
        .to_dict("records")
    )

    return {
        "user_id": user_id,
        "recommendations": rec_ids,
        "history": history,
    }
