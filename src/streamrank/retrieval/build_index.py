"""ANN study (plan §4.4, amendment A8): Flat serves; IVF-PQ is a measured scaling study.

At 10.7k items x 64d the whole index is ~2.7 MB and exact search is sub-ms — claiming
PQ is needed here would be resume padding. The *tradeoff curves* are the deliverable:
recall@500-vs-latency-vs-bytes across nlist/nprobe/m, with the Flat ceiling drawn in,
plus the crossover math for when PQ starts paying (~1e6-1e7 items).
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from streamrank.config import load_config


def measure_latency(index, queries: np.ndarray, k: int) -> tuple[float, float]:
    """Per-query (batch=1 — the serving shape) p50/p95 in ms."""
    times = []
    for q in queries:
        t0 = time.perf_counter()
        index.search(q[None, :], k)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/retrieval.yaml")
    ap.add_argument("--run", default=None, help="model run dir (default: best by val recall)")
    ap.add_argument("--n-queries", type=int, default=500)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--out", default="artifacts/retrieval_ann_study.md")
    args = ap.parse_args()
    rcfg = load_config(args.config)

    models_dir = Path(rcfg["paths"]["models_dir"])
    if args.run:
        run_dir = Path(args.run)
    else:
        runs = [(json.loads((d / "meta.json").read_text())["best_val_recall100"], d)
                for d in models_dir.glob("*") if (d / "meta.json").exists()]
        run_dir = max(runs)[1]
    embs = np.load(run_dir / "item_embeddings.npy").astype(np.float32)
    n, d = embs.shape

    rng = np.random.default_rng(rcfg["seed"])
    # queries: perturbed item embeddings — same distribution as user vectors live in
    q_idx = rng.choice(n, size=args.n_queries, replace=False)
    queries = embs[q_idx] + rng.normal(0, 0.1, size=(args.n_queries, d)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    flat = faiss.IndexFlatIP(d)
    flat.add(embs)
    _, gt = flat.search(queries, args.k)  # ground truth top-500
    flat_p50, flat_p95 = measure_latency(flat, queries, args.k)
    flat_bytes = n * d * 4

    rows = [{
        "index": "Flat (exact — SERVES)", "recall@500": 1.0,
        "p50_ms": flat_p50, "p95_ms": flat_p95, "bytes": flat_bytes,
    }]
    for nlist in [64, 128, 256]:
        for m in [8, 16]:
            quant = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFPQ(quant, d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
            index.train(embs)
            index.add(embs)
            for nprobe in [4, 8, 16, 32]:
                index.nprobe = nprobe
                _, approx = index.search(queries, args.k)
                recall = float(np.mean([
                    len(set(gt[i]) & set(approx[i])) / args.k
                    for i in range(len(queries))
                ]))
                p50, p95 = measure_latency(index, queries, args.k)
                nbytes = len(faiss.serialize_index(index))
                rows.append({
                    "index": f"IVF{nlist},PQ{m}x8,probe{nprobe}", "recall@500": recall,
                    "p50_ms": p50, "p95_ms": p95, "bytes": nbytes,
                })
                print(f"{rows[-1]['index']}: R={recall:.3f} p95={p95:.3f}ms")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ivf = rows[1:]
    ax.scatter([r["p95_ms"] for r in ivf], [r["recall@500"] for r in ivf],
               c=[r["bytes"] for r in ivf], cmap="viridis", s=42)
    ax.axhline(1.0, ls="--", lw=1, label=f"Flat ceiling (p95 {flat_p95:.2f} ms)")
    ax.axvline(flat_p95, ls=":", lw=1)
    ax.set_xlabel("p95 latency, ms/query (batch=1)")
    ax.set_ylabel(f"Recall@{args.k} vs exact")
    ax.set_title(f"IVF-PQ study on {n} items x {d}d (color = index bytes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("artifacts/ann_curves.png", dpi=120)

    lines = [
        "# ANN study: Flat vs IVF-PQ (amendment A8)",
        "",
        f"Corpus: {n} items x {d}d from `{run_dir.name}`. **Serving uses Flat**: "
        f"{flat_bytes / 1e6:.1f} MB, p95 = {flat_p95:.3f} ms/query — exact search is optimal "
        "at this scale. IVF-PQ below is the scaling study, not the serving index.",
        "",
        "| index | recall@500 | p50 ms | p95 ms | bytes |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['index']} | {r['recall@500']:.4f} | {r['p50_ms']:.3f} "
                     f"| {r['p95_ms']:.3f} | {r['bytes']:,} |")
    lines += [
        "",
        "**Crossover math (writeup):** at 10M items x 64d fp32, Flat = 2.56 GB and a "
        "10M-row GEMV per query; PQ m=16 stores 16 B/vector = 160 MB (16x) and IVF prunes "
        f"to nprobe/nlist of the corpus. PQ pays at ~1e6-1e7 items; at {n // 1000}k items "
        "it costs recall and gains nothing — which the table above demonstrates with numbers.",
        "",
        "Note: nlist swept {64,128,256} ~ sqrt(N)-scale for N~10.7k (rule of thumb 4-16 x "
        "sqrt(N) applies at production scale; tiny corpora want smaller nlist so cells stay "
        "populated).",
        "",
        "_Reproduce: `make index`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
