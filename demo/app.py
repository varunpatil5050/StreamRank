"""Thin StreamRank demo (MASTER_SPEC: one screen, never the centerpiece).

Shows the retrieve->rank->serve funnel for a user: stage latencies, the 500->50->10
narrowing, and the top-10 with per-item p_engage / predicted-watch reasons. Hits the running
FastAPI service (`make serve`). The feedback button demonstrates the live-update path.
"""

import os

import requests
import streamlit as st

API = os.environ.get("STREAMRANK_API", "http://localhost:8000")

st.set_page_config(page_title="StreamRank", layout="centered")
st.title("StreamRank — short-video funnel")
st.caption("retrieve 500 → rank 50 → serve 10 · two-tower (R1b) + SeqRank transformer")

col1, col2 = st.columns([3, 1])
user_id = col1.text_input("User ID", value="14")
k = col2.number_input("k", 1, 50, 10)

if st.button("Recommend", type="primary"):
    try:
        r = requests.post(f"{API}/recommend", json={
            "user_id": str(user_id), "k": int(k),
            "context": {"session_id": "demo", "ts": 1598900000},
        }, timeout=5)
        r.raise_for_status()
        st.session_state.resp = r.json()
    except Exception as e:
        st.error(f"API error ({e}). Is `make serve` running on {API}?")

resp = st.session_state.get("resp")
if resp:
    lat = resp["stage_latencies_ms"]
    st.subheader("Funnel")
    fc = st.columns(4)
    fc[0].metric("retrieve", "500", f'{lat.get("retrieve", 0):.1f} ms')
    fc[1].metric("rank", "50", f'{lat.get("rank", 0):.1f} ms')
    fc[2].metric("serve", str(len(resp["items"])), f'{lat.get("rerank", 0):.1f} ms')
    fc[3].metric("total", "", f'{lat.get("total", 0):.1f} ms')

    pol = resp["policy"]
    st.caption(f"retriever `{pol['retriever']}` · ranker `{pol['ranker']}` · "
               f"reranker `{pol['reranker']}`"
               + (f" · ⚠️ fallbacks: {pol['fallbacks']}" if pol["fallbacks"] else ""))

    st.subheader(f"Top {len(resp['items'])}")
    for i, item in enumerate(resp["items"], 1):
        c = st.columns([1, 3, 4])
        c[0].write(f"**{i}**")
        c[1].write(f"item `{item['item_id']}`")
        c[2].write(f"score {item['score']:.3f}"
                   + (f" · {item['reason']}" if item.get("reason") else ""))

    st.divider()
    st.caption("Simulate an interaction (writes to the online history, then re-recommend "
               "to see the feed shift — the Phase 3 live-update path).")
    fb = st.columns([2, 2, 1])
    fb_item = fb[0].text_input("item_id", value=resp["items"][0]["item_id"])
    fb_type = fb[1].selectbox("event", ["watch", "like", "skip", "share"])
    if fb[2].button("Send"):
        requests.post(f"{API}/feedback", json={
            "user_id": str(user_id), "item_id": str(fb_item), "event_type": fb_type,
            "watch_ratio": 1.5 if fb_type in ("watch", "like", "share") else 0.0,
            "session_id": "demo", "ts": 1598900001,
        }, timeout=5)
        st.success("Sent. Click Recommend again to see the updated feed.")
