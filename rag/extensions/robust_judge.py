"""Run the course's answer judge, but survive judge replies with broken JSON.

Why: the judge (ELM, temperature 0) sometimes returns its marks in malformed
JSON, e.g. an unescaped quote inside the explanation. The course parser then
fails, retries get the same reply, and evaluate_answers.py stops.

What this does: exactly the same as scripts/evaluate_answers.py (same rubric,
prompt, model, cache, outputs and options), with one change to reading the
judge's reply:
  1. Try the course's normal parser first.
  2. Only if that fails, pull out the three integer marks with a pattern
     search ("correctness": 3, ...). The marks must still be whole numbers
     0-4; if any mark is missing the reply is rejected as before.
  3. Repaired replies are labelled "[repaired JSON]" in the explanation and
     counted at the end, so they can be reported.

Use it exactly like evaluate_answers.py, for every strategy, so the
comparison stays fair:
  python rag/extensions/robust_judge.py --split practice \
      --candidates rag/results/ctx/practice_topk_k5.jsonl \
      --repeats 2 --out-dir rag/results/ctx/judge_practice_topk_k5
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.evaluation.answer_judge import Judge
import evaluate_answers as course_script

KEYS = ("correctness", "grounding", "completeness")


class RobustJudge(Judge):
    repaired = 0

    @staticmethod
    def parse(raw):
        try:
            return Judge.parse(raw)          # the course's parser, unchanged
        except Exception:
            pass
        obj = {}
        for key in KEYS:
            m = re.search(rf'"{key}"\s*:\s*(\d+)', raw)
            if not m:
                raise ValueError(f"judge reply unreadable: no {key} mark")
            value = int(m.group(1))
            if value < 0 or value > 4:
                raise ValueError(f"{key} outside 0..4")
            obj[key] = value
        m = re.search(r'"explanation"\s*:\s*"(.*)', raw, flags=re.S)
        text = m.group(1).rstrip().rstrip("}").rstrip().rstrip('"') if m else ""
        obj["explanation"] = "[repaired JSON] " + text
        RobustJudge.repaired += 1
        return obj


if __name__ == "__main__":
    course_script.Judge = RobustJudge        # the course script now uses our parser
    course_script.main()
    print(f"Judge replies repaired in this run: {RobustJudge.repaired}")