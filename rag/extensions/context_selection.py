"""Context-selection strategies for the RAG investigation.

Every strategy receives the retriever's ranked list (best first) and decides
WHICH evidence text goes into the prompt. No strategy may look at the qrels:
they only use information a real system has at question time.

Each select() returns a dict:
    record_ids  - the documents that contributed evidence (in prompt order)
    texts       - the evidence pieces, one per [Document i] block
"""
from __future__ import annotations

import re
import numpy as np


def count_words(text: str) -> int:
    return len(text.split())


def first_words(text: str, n: int) -> str:
    return " ".join(text.split()[:n])


def build_prompt(transcript: str, texts: list[str]) -> str:
    """Exactly the same template as src/context_builder.py (SimpleContextBuilder).

    Keeping the template identical means the ONLY thing that changes between
    strategies is the evidence itself.
    """
    evidence = "\n\n".join(
        f"[Document {i}]\n{text}" for i, text in enumerate(texts, start=1)
    )
    return (
        "Answer the question using the retrieved evidence below. "
        "If the evidence is insufficient, say so.\n\n"
        f"Question:\n{transcript}\n\n"
        f"Evidence:\n{evidence}"
    )


class TopK:
    """Baseline family: the first k documents, full text. k=5 is the course baseline."""

    def __init__(self, k: int):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.name = f"topk_k{k}"

    def select(self, query_vec, ranked_ids, data):
        ids = ranked_ids[: self.k]
        return {"record_ids": ids, "texts": [data.record_text(r) for r in ids]}


class WordBudget:
    """Fill the prompt with the best-ranked documents until a word budget is used.

    Documents are added whole while they fit. The first document that does not
    fit is cut to the remaining words, then we stop. So every prompt carries at
    most `budget` words of evidence, however long the documents are.
    """

    def __init__(self, budget: int):
        if budget < 1:
            raise ValueError("budget must be positive")
        self.budget = budget
        self.name = f"budget_w{budget}"

    def select(self, query_vec, ranked_ids, data):
        ids, texts, left = [], [], self.budget
        for rid in ranked_ids:
            if left <= 0:
                break
            text = data.record_text(rid)
            n = count_words(text)
            if n > left:
                text = first_words(text, left)
                n = left
            ids.append(rid)
            texts.append(text)
            left -= n
        return {"record_ids": ids, "texts": texts}


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


class SentenceSelect:
    """Keep only the sentences most similar to the question, up to a word budget.

    1. Take the top `pool` documents (can reach beyond the top 5).
    2. Split them into sentences and embed every sentence with the same encoder.
    3. Rank sentences by similarity to the query vector; keep the best ones
       until the word budget is used.
    4. Put the kept sentences back in their documents' order (document rank,
       then original sentence order), so each [Document i] block still reads
       naturally.

    The extra cost is step 2: embedding many sentences per question.
    """

    def __init__(self, encoder, budget: int, pool: int = 20, batch_size: int = 64):
        if budget < 1 or pool < 1:
            raise ValueError("budget and pool must be positive")
        self.encoder = encoder
        self.budget = budget
        self.pool = pool
        self.batch_size = batch_size
        self.name = f"sentences_w{budget}_p{pool}"

    def select(self, query_vec, ranked_ids, data):
        sents = []  # (doc_rank, sent_index, record_id, sentence)
        for d, rid in enumerate(ranked_ids[: self.pool]):
            for s, sent in enumerate(split_sentences(data.record_text(rid))):
                sents.append((d, s, rid, sent))
        if not sents:
            return {"record_ids": [], "texts": []}

        vecs = self.encoder.encode_batch([x[3] for x in sents], self.batch_size)
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        scores = vecs @ q

        kept, left = [], self.budget
        for i in np.argsort(-scores, kind="stable"):
            if left <= 0:
                break
            n = count_words(sents[i][3])
            if n > left and kept:   # skip sentences that no longer fit
                continue
            kept.append(sents[i] if n <= left
                        else (*sents[i][:3], first_words(sents[i][3], left)))
            left -= min(n, left)

        kept.sort(key=lambda x: (x[0], x[1]))
        ids, texts = [], []
        for d, s, rid, sent in kept:
            if ids and ids[-1] == rid:
                texts[-1] += " " + sent
            else:
                ids.append(rid)
                texts.append(sent)
        return {"record_ids": ids, "texts": texts}