"""Run one context-selection strategy over a split and save answers + costs.

Differences from scripts/generate_answers.py, all for a fair comparison:
  * Reads questions from the transcript cache: ASR is NOT re-run, so every
    strategy sees exactly the same transcripts.
  * Applies a context-selection strategy (extensions/context_selection.py).
  * Records costs per question: evidence words, prompt/answer tokens from the
    ELM reply, and the time of each stage.
  * Can resume: if the output file exists with the same settings, questions
    already done are skipped (useful when a GPU/Slurm session times out).

The output JSONL works directly with scripts/evaluate_answers.py.

Examples (from the repository root):
  python rag/extensions/run_context_experiment.py --split practice --strategy topk --k 5 \
      --output rag/results/ctx/practice_topk_k5.jsonl
  python rag/extensions/run_context_experiment.py --split practice --strategy budget --budget 300 \
      --output rag/results/ctx/practice_budget_w300.jsonl
  python rag/extensions/run_context_experiment.py --split practice --strategy sentences \
      --budget 300 --pool 20 --output rag/results/ctx/practice_sentences_w300_p20.jsonl
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions"))

import argparse
import json
import time

import numpy as np

from context_selection import (
    TopK, WordBudget, SentenceSelect, build_prompt, count_words,
)


class QuietEncoder:
    """Wraps src.encoder.LocalEncoder; adds batch encoding without a progress bar."""

    def __init__(self, local_encoder):
        self.inner = local_encoder

    def encode(self, text):
        return self.inner.encode(text)

    def encode_batch(self, texts, batch_size=64):
        arr = self.inner.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return np.asarray(arr, dtype=np.float32)


def make_generator():
    """Same request as src/generator.py, but also returns ELM's token counts."""
    from src.generator import ELMGenerator

    class UsageGenerator(ELMGenerator):
        def generate(self, prompt: str):
            start = time.perf_counter()
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {   # identical system message to src/generator.py
                        "role": "system",
                        "content": (
                            "Use the supplied evidence to answer the user's question. "
                            "Do not invent facts that are unsupported by the evidence."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            usage = getattr(response, "usage", None)
            return {
                "answer": response.choices[0].message.content.strip(),
                "latency_ms": elapsed_ms,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "model": self.model,
            }

    return UsageGenerator()


def load_transcripts(path: Path):
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["query_id"]] = row["transcript"]
    return out


def load_done(path: Path, config: dict):
    """Query IDs already in the output; refuse to mix different settings."""
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("config") != config:
                raise SystemExit(
                    f"{path} was made with different settings:\n  {row.get('config')}\n"
                    f"Use a new --output filename for this run."
                )
            done.add(row["query_id"])
    return done


def make_strategy(args, encoder):
    if args.strategy == "topk":
        return TopK(args.k)
    if args.strategy == "budget":
        return WordBudget(args.budget)
    return SentenceSelect(encoder, args.budget, pool=args.pool)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["practice", "dev"], required=True)
    ap.add_argument("--strategy", choices=["topk", "budget", "sentences"], required=True)
    ap.add_argument("--k", type=int, default=5, help="topk: number of documents")
    ap.add_argument("--budget", type=int, default=300, help="budget/sentences: evidence words")
    ap.add_argument("--pool", type=int, default=20,
                    help="documents retrieved per question (sentences reads all of them)")
    ap.add_argument("--transcripts", type=Path, default=None,
                    help="default: rag/.cache/<split>_transcripts_torch.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N questions (testing only)")
    ap.add_argument("--device", default="cpu", help="device for the enc_a encoder")
    ap.add_argument("--dry-run", action="store_true",
                    help="build prompts and record sizes, but make NO ELM calls")
    args = ap.parse_args()

    if args.strategy == "topk" and args.k > args.pool:
        ap.error("--k cannot be larger than --pool")

    from src.data import CourseData
    from src.encoder import LocalEncoder
    from src.retriever import ExactDenseRetriever

    data_dir = ROOT / "data" / "rag_corpus"
    data = CourseData(data_dir)
    transcripts_path = args.transcripts or ROOT / ".cache" / f"{args.split}_transcripts_torch.jsonl"
    transcripts = load_transcripts(transcripts_path)

    items = data.audio_items(args.split)
    if args.limit:
        items = items[: args.limit]
    missing = [it["query_id"] for it in items if it["query_id"] not in transcripts]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no cached transcript in "
                         f"{transcripts_path} (e.g. {missing[0]}). Create the cache first.")

    encoder = QuietEncoder(LocalEncoder(ROOT / "models" / "enc_a", device=args.device))
    retriever = ExactDenseRetriever(
        data_dir / "embeddings" / "corpus_enc_a.npy",
        data_dir / "embeddings" / "corpus_enc_a_ids.json",
    )
    strategy = make_strategy(args, encoder)
    generator = None if args.dry_run else make_generator()

    config = {
        "strategy": strategy.name, "pool": args.pool, "split": args.split,
        "transcripts": transcripts_path.name, "dry_run": args.dry_run,
        "model": None if generator is None else generator.model,
    }
    done = load_done(args.output, config)
    todo = [it for it in items if it["query_id"] not in done]
    print(f"{strategy.name}: {len(done)} already done, {len(todo)} to run", flush=True)

    # Warm-up (not recorded): load encoder weights and touch the corpus matrix,
    # so the first measured question is not a cold start.
    retriever.retrieve(encoder.encode("warm up"), k=args.pool)
    if isinstance(strategy, SentenceSelect):
        encoder.encode_batch(["warm up sentence one.", "warm up sentence two."])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as out:
        for n, item in enumerate(todo, start=1):
            qid = item["query_id"]
            transcript = transcripts[qid]

            t0 = time.perf_counter()
            qvec = encoder.encode(transcript)
            encode_ms = (time.perf_counter() - t0) * 1000.0

            ret = retriever.retrieve(qvec, k=args.pool)

            t0 = time.perf_counter()
            chosen = strategy.select(qvec, ret["record_ids"], data)
            selection_ms = (time.perf_counter() - t0) * 1000.0

            prompt = build_prompt(transcript, chosen["texts"])

            if generator is None:
                gen = {"answer": "", "latency_ms": 0.0, "prompt_tokens": None,
                       "completion_tokens": None}
            else:
                gen = generator.generate(prompt)

            row = {
                "query_id": qid,
                "split": args.split,
                "transcript": transcript,
                "answer": gen["answer"],
                "config": config,
                "selected_record_ids": chosen["record_ids"],
                "retrieved_record_ids": ret["record_ids"],
                "n_evidence_blocks": len(chosen["texts"]),
                "evidence_words": sum(count_words(t) for t in chosen["texts"]),
                "prompt_chars": len(prompt),
                "prompt_tokens": gen["prompt_tokens"],
                "completion_tokens": gen["completion_tokens"],
                "answer_words": count_words(gen["answer"]),
                "timing": {
                    "encode_ms": encode_ms,
                    "retrieval_ms": ret["latency_ms"],
                    "selection_ms": selection_ms,
                    "generation_ms": gen["latency_ms"],
                },
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n:>3}/{len(todo)}] {qid} words={row['evidence_words']:>4} "
                  f"tokens_in={row['prompt_tokens']} gen_ms={gen['latency_ms']:.0f}",
                  flush=True)


if __name__ == "__main__":
    main()