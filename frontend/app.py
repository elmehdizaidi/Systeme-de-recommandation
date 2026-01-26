from __future__ import annotations

import math
from typing import Any, Dict, Optional

import requests
import streamlit as st


DEFAULT_API_BASE = "http://127.0.0.1:8000"


def api_get(api_base: str, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    url = f"{api_base}{path}"
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}: {r.text}")
    return r.json()


def render_image(api_base: str, product_id: int) -> None:
    """
    Images are served by the API proxy: /image/{product_id}
    """
    st.image(f"{api_base}/image/{int(product_id)}", use_container_width=True)


def render_product_card(api_base: str, item: Dict[str, Any]) -> None:
    pid = item.get("product_id")
    name = item.get("name") or ""
    article_type = item.get("articleType") or ""

    if pid is not None:
        render_image(api_base, int(pid))
    else:
        st.info("No product_id")

    st.caption(f"product_id={pid}")
    if article_type:
        st.caption(article_type)
    if name:
        st.write(name)


# ---------- Streamlit page ----------

st.set_page_config(page_title="Ecommerce Reco Demo", layout="wide")
st.title("Ecommerce Recommendation Demo")

with st.sidebar:
    st.subheader("Settings")
    api_base = st.text_input("API base URL", value=DEFAULT_API_BASE)
    st.caption("API must be running (uvicorn).")

tab_img, tab_user = st.tabs(["Image similarity", "User recommendations"])


# ---------- Image similarity tab ----------

with tab_img:
    st.subheader("Image similarity (product → similar products)")

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        product_id = st.number_input("product_id", min_value=0, value=15970, step=1)
    with c2:
        k = st.slider("k", min_value=1, max_value=30, value=10)
    with c3:
        pool = st.slider("pool", min_value=10, max_value=1000, value=200, step=10)
    with c4:
        filter_type = st.checkbox("filter_type (articleType)", value=True)

    if st.button("Find similar products", type="primary"):
        try:
            data = api_get(
                api_base,
                "/similar-products",
                params={
                    "product_id": int(product_id),
                    "k": int(k),
                    "pool": int(pool),
                    "filter_type": str(filter_type).lower(),
                },
            )
        except Exception as e:
            st.error(str(e))
        else:
            query = data.get("query", {})
            recs = data.get("recommendations", [])

            st.markdown("### Query product")
            q1, q2 = st.columns([1, 2])
            with q1:
                render_product_card(api_base, query)
            with q2:
                st.json(query)

            st.markdown("### Recommendations")
            if not recs:
                st.warning("No recommendations returned.")
            else:
                n_cols = 5
                rows = math.ceil(len(recs) / n_cols)
                idx = 0
                for _ in range(rows):
                    cols = st.columns(n_cols)
                    for col in cols:
                        if idx >= len(recs):
                            break
                        with col:
                            render_product_card(api_base, recs[idx])
                        idx += 1


# ---------- User recommendation tab ----------

with tab_user:
    st.subheader("User recommendations (user → top-k products)")

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        user_id = st.number_input("user_id", min_value=0, value=189033, step=1)
    with c2:
        k_user = st.slider("k (user)", min_value=1, max_value=50, value=10)
    with c3:
        beta = st.slider("beta (re-buy boost)", min_value=0.0, max_value=5.0, value=1.5, step=0.1)

    if st.button("Recommend for user", type="primary"):
        try:
            data = api_get(
                api_base,
                "/recommend-user",
                params={
                    "user_id": int(user_id),
                    "k": int(k_user),
                    "beta": float(beta),
                },
            )
        except Exception as e:
            st.error(str(e))
        else:
            history = data.get("history", [])
            recs = data.get("recommendations", [])

            st.markdown("### History (train sample)")
            if history:
                st.dataframe(history, use_container_width=True)
            else:
                st.info("No history returned (cold-start user?)")

            st.markdown("### Recommendations")
            if recs:
                st.dataframe(recs, use_container_width=True)
            else:
                st.warning("No recommendations returned.")

            with st.expander("Raw JSON"):
                st.json(data)
