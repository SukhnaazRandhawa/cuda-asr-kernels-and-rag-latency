# RAG experiment notes

## Setup 
- GPU: NVIDIA H200 MIG slice (1g.18gb) on node saxa
- Retrieval: enc_a encoder on CPU (`--device cpu`), k = 5 documents
- ELM model: utter-project/EuroLLM-22B-Instruct-2512 (default in .env)
- Course data: 24,000 documents, 350 practice + 125 dev audio questions

## Run 1: one query, PyTorch ASR (ASR_CUDA=none)
- Query: q_7e9a0f2716c017d2 (first practice query)
- Transcript: "Understanding sales tax implications when purchasing items in a retail store."
- Retrieved 5 documents, similarity scores 0.870 to 0.877 (very close together)
- Raw output: rag/results/query1_baseline_torch.json

| Stage | Time | Share of total |
|---|---|---|
| ASR (speech to text) | 1,877 ms | 33% |
| Embedding (question to 384 numbers) | 71 ms | 1% |
| Retrieval (search 24,000 documents) | 3.9 ms | 0.07% |
| Generation (ELM writes the answer) | 3,723 ms | 66% |
| Total | 5,675 ms | |

### Observations
1. Generation (ELM) takes about two thirds of the time, ASR about one third.
   Retrieval is almost free (under 4 ms).
   -> A faster search (ANN index) would barely change total time here.
   -> Context selection affects the biggest stage (generation).
2. The answer is grounded in the evidence, but some evidence is off-topic.
   The question is about buying items as a customer, but the answer includes
   business advice ("As a single-owner LLC...") copied from document 1.
   -> Context selection or reranking could help ELM get better or fewer documents.
3. The 5 retrieval scores are very close (0.870 to 0.877), so the ranking is not confident.

## Run 2 and 3: same query, new GPU session (7 Nov 2026)
- GPU: NVIDIA H200, WHOLE GPU this time (not MIG), node saxa
- Raw outputs: rag/results/query1_baseline_torch.json (PyTorch ASR),
  rag/results/query1_cuda_all.json (our CUDA kernels)

| Stage | 6 Nov, MIG, PyTorch | 7 Nov, whole H200, PyTorch (1st run) | 7 Nov, whole H200, our kernels (2nd run) |
|---|---|---|---|
| ASR | 1,877 ms | 40,922 ms | 1,834 ms |
| Embedding | 71 ms | 22,399 ms | 4,432 ms |
| Retrieval | 3.9 ms | 1,010 ms | 189 ms |
| Generation | 3,723 ms | 6,843 ms | 2,961 ms |
| Total | 5,675 ms | 71,340 ms | 9,429 ms |

### Observations
1. Correctness: our CUDA kernels give exactly the same transcript as PyTorch,
   so retrieval (documents and scores) is identical too.
2. ELM's answer wording differs between runs even with the same prompt
   (the model has some randomness) -> judge answers over many queries.
3. Timings are very noisy for single queries:
   - Embedding and retrieval do identical CPU work but took 71 ms / 22,399 ms / 4,432 ms.
   - The first run in a new session is much slower (cold start: GPU init,
     loading embeddings from the network home folder, library warm-up).
   - The node is shared (only 2 CPU cores requested), and ELM is a shared server.
   -> For real measurements: do a warm-up run first, run many queries,
      report averages, and always use the same GPU type.

## Step 5: retrieval baseline, all 350 practice questions (7 Nov 2026)
- Setup: ASR_CUDA=all (our kernels), whole H200, enc_a on CPU, exact search
- Transcripts cached in rag/.cache/practice_transcripts.jsonl (reuse for all later comparisons)
- Raw output: rag/results/step5_retrieval_baseline.txt

| Metric | Value |
|---|---|
| Recall@5 | 0.421 |
| Recall@10 | 0.480 |
| Recall@20 | 0.579 |
| Recall@100 | 0.770 |
| MRR@10 | 0.489 |
| NDCG@10 | 0.420 |

Per-question Recall@10: 111 found all (32%), 117 partial (33%), 122 found none (35%).

### Observations
1. About a third of questions have NO relevant document in the top 10,
   so their answers are built on wrong evidence.
2. Recall grows a lot deeper in the list (42% top 5 -> 77% top 100):
   relevant documents are often found but ranked too low.
   -> Reranking the top 20/100 could pull them into the top 5.
   -> Retrieval depth / context selection: more documents = more relevant ones,
      but also more noise and a bigger prompt.


## Step 6: answer generation and judging, first 5 practice questions (7 Nov 2026)
- Setup: ASR_CUDA=all, whole H200, k = 5 documents, ELM model EuroLLM-22B (default)
- Answers: rag/results/sample_answers.jsonl; judge output: rag/results/sample_judge/

| # | Topic | Retrieval R@10 | Answer score (0-1) |
|---|---|---|---|
| 1 | Sales tax when buying in a store | 0.5 | 0.333 |
| 2 | Initial stock price at market opening | 1.0 | 0.417 |
| 3 | Fund availability after credit card deposit | 0.0 | 0.000 |
| 4 | Negative P/E ratio | 1.0 | 0.500 |
| 5 | Adding a vehicle to a GICO (GEICO?) policy | 0.333 | 0.417 |
| | Average | | 0.333 |

### Observations
1. Q3 found no relevant documents and scored 0: the answer was about billing
   cycles, not fund availability. Bad retrieval -> confidently wrong answer.
2. Even with all relevant documents found (Q2, Q4), answers only scored 0.42-0.50,
   so answer generation (prompt, noisy evidence) also matters.
3. Q5's answer admitted the evidence did not cover the question.
   Transcript says "GICO" (probably GEICO) -> possible ASR error.
4. Only 5 questions: a first look, not a reliable baseline. Need 30-50+.
5. First query again much slower (44 s vs 4-9 s): cold start. Treat as warm-up.

### Step 6 detailed scores (each 0-4), 5 questions
| Score | Mean |
|---|---|
| Correctness | 1.6 |
| Grounding | 1.4 |
| Completeness | 1.0 |
| Normalised (sum / 12) | 0.333 |

- Judge model = generation model (EuroLLM-22B), judged once (repeats = 1), coverage 5/350.
- Weakest: completeness (answers miss key points), then grounding (unsupported claims,
  e.g. "Dutch auction system" in Q2). Fits Step 5: when relevant documents are not in
  the top 5, ELM cannot include their key points and fills gaps with off-topic content.
- The judge is fallible: Q4 explanation contradicts itself; Q3 explanation misdescribes
  the answer (says "cash advances", answer was about billing cycles).
  -> For real experiments: judge more questions, use --repeats, consider a separate
     judge model (ELM_JUDGE_MODEL), and read some explanations by hand.


## Pilot 1: context selection (number of documents sent to ELM)
Question: if ELM gets 1, 3, 5 or 10 documents, how do answer quality and generation time change?
Setup: same 20 practice questions (--limit 20), ASR_CUDA=all, judge = EuroLLM-22B, repeats = 1

| k (documents) | Correctness | Grounding | Completeness | Score (0-1) | Gen. time mean / median |
|---|---|---|---|---|---|
| 1 | 1.00 | 1.15 | 0.90 | 0.254 | 2,222 / 1,789 ms |
| 3 | 1.20 | 1.35 | 1.05 | 0.300 | 3,662 / 3,038 ms |
| 5 (baseline) | 1.30 | 1.25 | 1.00 | 0.296 | 4,560 / 4,973 ms |
| 10 | 1.00 | 0.95 | 0.75 | 0.225 | 4,594 / 4,828 ms |

Notes on k=1 vs k=5:
- Generation ~2-2.8x faster with k=1 (smaller prompt).
- Score dropped slightly (0.296 -> 0.254); zero-score answers 9 -> 12 of 20.
- Questions moved both ways: Q2, Q8 worse; Q14, Q18, Q20 better with 1 document
  -> extra documents sometimes help, sometimes add noise.
- The quality difference (0.04) is within run-to-run noise (Q4 varied by 0.08 with
  identical settings) -> need more questions and repeated judging to confirm.



  ### Pilot 1 findings (20 questions, judged once)
1. Quality peaks at k = 3-5 (~0.30) and drops at k = 10 (0.225), even though k = 10
   includes more relevant documents (Recall@10 0.48 vs Recall@5 0.42).
   Grounding and completeness drop most -> extra documents are mostly noise.
2. k = 3 matches k = 5 quality (0.300 vs 0.296) but is ~20-40% faster
   (mean 3.7 vs 4.6 s, median 3.0 vs 5.0 s). Most promising trade-off.
3. Generation time does not grow with prompt size: k = 10 is no slower than k = 5
   despite double the evidence (prompt is not truncated: checked context_builder.py).
   Likely because writing the answer token by token dominates, not reading the prompt.
   -> Check: average answer length per k.
4. Speed differences are clear; quality differences of a few hundredths are within
   run-to-run noise -> a full study needs 50-100 questions and --repeats.


### Pilot 1: why generation time behaves this way
| k | Avg answer length | Gen. mean | Time per word |
|---|---|---|---|
| 1 | 100 words | 2,222 ms | 22.2 ms |
| 3 | 164 words | 3,662 ms | 22.3 ms |
| 5 | 192 words | 4,560 ms | 23.8 ms |
| 10 | 192 words | 4,594 ms | 23.9 ms |

- Time per word is nearly constant (~22-24 ms), so generation time is set by
  answer length (writing token by token), not by prompt length.
- Reading more evidence costs little: time per word rises only slightly with k
  (prompt is processed in parallel in one pass).
- k=10 answers are as long as k=5 but score lower: extra documents reduce
  accuracy without changing length.
- k=1 is ~2x faster mainly because ELM writes ~half as much.
- Caveat: measured in words, not tokens.


### Pilot 2: Batching (350 practice questions, cached transcripts, no ELM calls)
Script: rag/extensions/batching_pilot.py (new; baseline pipeline unchanged). Median of 3 runs.

| Stage | Device | One at a time | Batched (best) | Speedup |
|---|---|---|---|---|
| Embedding | CPU | 13.9 ms/q | 6.1 ms/q (bs 32) | ~2.3x |
| Embedding | GPU | 4.45 ms/q | 0.15 ms/q (bs 128) | ~29x |
| Retrieval | CPU (numpy) | 1.12 ms/q | 0.24 ms/q (all 350) | ~4.6x |

- GPU gains far more: one short query cannot fill the GPU, so per-call overhead dominates.
- CPU embedding is best at bs 32 and slower at bs 128 (padding to the longest query, cache effects).
- Retrieval batching = one large matrix multiply instead of 350 small ones.
- Same top-5 for 350/350 (GPU run) and 349/350 (CPU run); the difference is likely a near-tie at
  rank 5 caused by floating-point summation order.
- End-to-end impact is ~0.1%: saves ~5 ms per query out of ~5 s; generation dominates (Amdahl's law).

## ASR check: our kernels vs PyTorch (10 Nov 2026)
- New cache: rag/.cache/practice_transcripts_torch.jsonl (ASR_CUDA=none, 350 lines)
- Compared with the kernel cache (ASR_CUDA=all): 350/350 transcripts identical.
- Retrieval with PyTorch transcripts: R@5 0.421, R@10 0.480, R@20 0.579,
  R@100 0.770, MRR@10 0.489, NDCG@10 0.420 (same as kernel run, as expected).
- Decision: all experiments from now use the PyTorch cache and ASR_CUDA=none.
- Raw output: rag/results/retrieval_baseline_torch.txt

## Baseline, full run: top-k k=5, 350 practice questions (10 Nov 2026)
- Script: rag/extensions/run_context_experiment.py, PyTorch transcript cache
- Output: rag/results/ctx/practice_topk_k5.jsonl (350/350 unique, 0 empty)
- Medians: evidence 839 words, prompt 1212 tokens, answer 215 tokens, generation 3.6 s
- Run interrupted by SSH drops; resumed without duplicates.

## Baseline judging (10 Nov 2026)
- Judge: rag/extensions/robust_judge.py (course judge + backup parser for broken JSON replies)
- Judge model: EuroLLM-22B (same as generator), --repeats 2, all 350 questions
- 19 of ~660 judge replies needed JSON repair (labelled "[repaired JSON]")
- Output: rag/results/ctx/judge_practice_topk_k5/