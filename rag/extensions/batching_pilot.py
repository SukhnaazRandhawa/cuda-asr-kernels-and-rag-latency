"""Batching pilot: one-at-a-time vs batched query embedding and retrieval.

Uses cached ASR transcripts, so it makes no ASR or ELM calls.

Example:
    python rag/extensions/batching_pilot.py --transcript-cache rag/.cache/practice_transcripts.jsonl --device cpu
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json
import statistics
import time

import numpy as np

from src.encoder import LocalEncoder
from src.retriever import ExactDenseRetriever


def load_transcripts(path: Path):
    texts = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(json.loads(line)["transcript"])
    return texts


def timed(fn, repeats):
    """Run fn `repeats` times and return the median wall time in ms."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transcript-cache", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch-sizes", default="1,8,32,128")
    args = ap.parse_args()

    texts = load_transcripts(args.transcript_cache)
    n = len(texts)
    data_dir = ROOT / "data/rag_corpus"
    encoder = LocalEncoder(ROOT / "models/enc_a", device=args.device)
    retriever = ExactDenseRetriever(data_dir / "embeddings/corpus_enc_a.npy",
                                    data_dir / "embeddings/corpus_enc_a_ids.json")
    model = encoder.model
    print(f"queries: {n}   device: {args.device}   repeats: {args.repeats}  (median reported)")

    # Warm-up, so cold-start cost is not counted.
    model.encode(texts[:16], batch_size=16, show_progress_bar=False)

    # ---------- 1. Query embedding ----------
    print("\n== Query embedding ==")
    print(f"{'mode':<22}{'total ms':>12}{'ms/query':>12}{'queries/s':>12}")

    def one_at_a_time():
        for t in texts:
            encoder.encode(t)

    ms = timed(one_at_a_time, args.repeats)
    print(f"{'one at a time':<22}{ms:>12.0f}{ms / n:>12.2f}{n / ms * 1000:>12.1f}")

    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        def batched():
            model.encode(texts, batch_size=bs, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
        ms = timed(batched, args.repeats)
        print(f"{'batch size ' + str(bs):<22}{ms:>12.0f}{ms / n:>12.2f}{n / ms * 1000:>12.1f}")

    # ---------- 2. Retrieval ----------
    q = model.encode(texts, batch_size=64, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    E = retriever.embeddings
    k = args.k

    print("\n== Exact retrieval ==")
    print(f"{'mode':<22}{'total ms':>12}{'ms/query':>12}{'queries/s':>12}")

    loop_results = []

    def retrieve_loop():
        loop_results.clear()
        for v in q:
            loop_results.append(retriever.retrieve(v, k=k)["record_ids"])

    ms = timed(retrieve_loop, args.repeats)
    print(f"{'one at a time':<22}{ms:>12.0f}{ms / n:>12.3f}{n / ms * 1000:>12.1f}")

    batch_results = []

    def retrieve_batched():
        batch_results.clear()
        scores = q @ E.T                                  # (n, corpus) in one matrix multiply
        idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        rows = np.arange(n)[:, None]
        order = np.argsort(-scores[rows, idx], axis=1)
        idx = idx[rows, order]
        for r in idx:
            batch_results.append([retriever.record_ids[int(i)] for i in r])

    ms = timed(retrieve_batched, args.repeats)
    print(f"{'batched (all at once)':<22}{ms:>12.0f}{ms / n:>12.3f}{n / ms * 1000:>12.1f}")

    same = sum(a == b for a, b in zip(loop_results, batch_results))
    print(f"\nsame top-{k} documents in both modes: {same}/{n}")


if __name__ == "__main__":
    main()