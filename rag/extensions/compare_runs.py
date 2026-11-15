"""Compare context-selection runs with the baseline: quality, evidence and cost.

For each run it prints:
  * answer score and the three judge dimensions (means),
  * the paired difference in answer score from the baseline, with a 95%
    bootstrap confidence interval over questions (same questions in both runs),
  * Hit: share of questions whose SELECTED evidence contains at least one
    relevant record (qrels are used only here, for evaluation),
  * answer score split by whether the evidence had a relevant record,
  * median evidence words, prompt tokens, answer tokens, generation time,
    and selection time.

Usage (from the repository root):
  python rag/extensions/compare_runs.py --split practice \
      --baseline topk_k5 --runs budget_w300 sentences_w300_p20
A run name NAME means answers in rag/results/ctx/<split>_NAME.jsonl and
judge scores in rag/results/ctx/judge_<split>_NAME/.
"""
from pathlib import Path
import argparse
import csv
import json
import random
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
CTX = ROOT / "results" / "ctx"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(split):
    rel = {}
    path = ROOT / "data" / "rag_corpus" / f"qrels_{split}.tsv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if float(row.get("score", 1)) > 0:
                rel.setdefault(row["query_id"], set()).add(row["record_id"])
    return rel


def load_run(split, name, qrels):
    answers = {r["query_id"]: r for r in read_jsonl(CTX / f"{split}_{name}.jsonl")}
    judged = {r["query_id"]: r for r in
              read_jsonl(CTX / f"judge_{split}_{name}" / "answer_judge_per_query.jsonl")}
    missing = set(answers) ^ set(judged)
    if missing:
        raise SystemExit(f"{name}: answers and judge scores cover different questions ({len(missing)})")
    for qid, a in answers.items():
        a["score"] = judged[qid]["normalised_answer_score"]
        for d in ("correctness", "grounding", "completeness"):
            a[d] = judged[qid][d]
        a["hit"] = bool(qrels.get(qid, set()) & set(a["selected_record_ids"]))
    return answers


def paired_ci(diffs, reps=10000, seed=13):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def med(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return st.median(vals) if vals else float("nan")


def med_t(rows, key):
    return st.median(r["timing"][key] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="practice", choices=["practice", "dev"])
    ap.add_argument("--baseline", default="topk_k5")
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()

    qrels = load_qrels(args.split)
    base = load_run(args.split, args.baseline, qrels)

    print(f"{'run':<22}{'n':>4}{'score':>7}{'corr':>6}{'grnd':>6}{'cmpl':>6}"
          f"{'diff vs base [95% CI]':>27}{'hit':>6}{'s|hit':>7}{'s|miss':>7}"
          f"{'words':>7}{'p_tok':>7}{'a_tok':>7}{'gen_s':>7}{'sel_ms':>8}")
    for name in [args.baseline] + args.runs:
        run = base if name == args.baseline else load_run(args.split, name, qrels)
        qids = sorted(set(run) & set(base))
        if len(qids) != len(base):
            print(f"  note: {name} has {len(qids)} of the baseline's {len(base)} questions")
        rows = [run[q] for q in qids]
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        if name == args.baseline:
            diff_txt = "-"
        else:
            diffs = [run[q]["score"] - base[q]["score"] for q in qids]
            lo, hi = paired_ci(diffs)
            diff_txt = f"{sum(diffs) / len(diffs):+.3f} [{lo:+.3f}, {hi:+.3f}]"
        hit_rows = [r for r in rows if r["hit"]]
        miss_rows = [r for r in rows if not r["hit"]]
        s_hit = sum(r["score"] for r in hit_rows) / len(hit_rows) if hit_rows else float("nan")
        s_miss = sum(r["score"] for r in miss_rows) / len(miss_rows) if miss_rows else float("nan")
        print(f"{name:<22}{len(rows):>4}{mean('score'):>7.3f}{mean('correctness'):>6.2f}"
              f"{mean('grounding'):>6.2f}{mean('completeness'):>6.2f}{diff_txt:>27}"
              f"{len(hit_rows) / len(rows):>6.2f}{s_hit:>7.3f}{s_miss:>7.3f}"
              f"{med(rows, 'evidence_words'):>7.0f}{med(rows, 'prompt_tokens'):>7.0f}"
              f"{med(rows, 'completion_tokens'):>7.0f}{med_t(rows, 'generation_ms') / 1000:>7.2f}"
              f"{med_t(rows, 'selection_ms'):>8.1f}")
    print("\nscore/corr/grnd/cmpl: means; hit: share of questions whose evidence holds a relevant "
          "record;\ns|hit, s|miss: mean score with/without one; words..sel_ms: medians per question.")


if __name__ == "__main__":
    main()