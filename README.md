# Offline Oncology RAG Agent

**A grounded, self-checking question-answering system for breast cancer literature, built to run fully offline.**

Given a natural-language question, the system retrieves the relevant passages from a curated document corpus,
reranks them, generates a cited answer with a local language model, and then checks that answer claim by claim
against the passages it cited. If the evidence is not there, it refuses to answer. Every claim can be traced
back to a source document, its section, and its publication year.

This is a final-year capstone project. This README is a usage guide.

---

## Where the project stands

The full pipeline is built and evaluated end to end: metadata extraction, document parsing, chunking, hybrid
indexing, retrieval, cross-encoder reranking, a retrieval safety net, offline answer generation, and a
deterministic faithfulness check. Given a question the system returns a cited answer, or a fixed no-evidence
response when the corpus does not support one.

Corpus: 47 breast cancer documents (NCCN, ASCO, and ESMO guidelines, landmark RCTs, meta-analyses) parsed into
2,272 indexed chunks. The system is evaluated against three separate question sets:

- **Gold set** (`eval/gold.jsonl`): 109 hand-verified queries (100 answerable + 9 unanswerable). The current
  system answers 98 of 100 and refuses all 9 negatives.
- **Held-out set**: 30 queries (20 answerable + 10 negatives), kept blind for the headline comparison. The
  system answers all 20 and refuses all 10, while the comparison systems answer every negative.
- **Demo bank**: 36 queries (18 answerable + 18 that should be refused), used as an abstention stress test.

Retrieval is tuned by direct measurement, not defaults. On the 47-document corpus, hybrid fusion reaches R@5 of
0.574 on the gold set (MRR 0.412), and the cross-encoder reranker raises it to 0.707 (MRR 0.559). The
generation step does not depend on the reranked top 5 alone: the retrieval safety net also passes the hybrid top 5
through (see stage 7 below).

---

## Pipeline

```
data/raw/*.pdf
      │
      ▼
[1] Metadata Extraction  ──  meta_builder.py   ──→ data/extracted/<doc_id>/meta.json
      │   offline ground truth → CrossRef → PubMed/Entrez → LLM, defensive merge
      ▼
[2] Document Parsing      ──  extract.py       ──→ data/extracted/<doc_id>/<doc_id>.md (+ figures/, tables)
      │   Docling: PDF → structured markdown, preserving headers/tables/figure placeholders
      ▼
[3] Figure Captioning     ──  caption.py        ──→ captions (EXCLUDED from the live corpus; see below)
      ▼
[4] Chunking               ──  chunk.py         ──→ data/chunks/chunks.jsonl
      │   header-aware split, cascading fallback for oversized sections, metadata baked into every chunk
      ▼
[5] Indexing                ──  embed.py         ──→ index/faiss.index, index/bm25.pkl, index/*.json
      │   dense (FAISS IndexFlatIP, MedCPT dual-encoder) + sparse (BM25Okapi)
      ▼
[6] Retrieval                ──  retrieve.py      ──→ ranked, source-attributed passages
      │   dense / hybrid (weighted fusion, alpha=0.5) / RRF, per-document diversity cap
      ▼
[7] Reranking + Safety Net   ──  rerank.py        ──→ top passages re-scored, trusted passages protected
      │   bge-reranker-v2-m3 over a 50-candidate pool → reranked top 5, plus the hybrid top 5 (safety net),
      │   deduplicated: the model sees 5–10 passages, 7.9 on average on the gold set
      ▼
[8] Answer Generation        ──  answer.py / prompt.py  ──→ cited answer, or a no-evidence refusal
      │   Qwen3-32B (Q6_K GGUF) via llama-cpp-python, temperature 0, grounding prompt
      ▼
[9] Faithfulness Check       ──  verify_answer.py ──→ per-claim verdict (supported / miscited / unsupported)
          deterministic: split answer into claims, check numbers and entities against the cited passage
```

`src/verify.py` runs a 4-check sanity suite (chunk quality, embedding sanity, dense retrieval smoke test,
BM25+RRF comparison) against the built index. It is the fastest way to confirm the pipeline is consistent after
a change.

---

## Setup

```bash
git clone <repo>
cd "Oncology Agent"
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# GPU box only: llama-cpp-python must be built with CUDA (H100 = arch 90); see requirements.txt
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=90" pip install --no-cache-dir llama-cpp-python
```

Answer generation (stage 8) loads the Qwen3-32B GGUF through llama-cpp-python and needs a GPU. Everything else,
including the whole retrieval side and the faithfulness check, runs on CPU.

No API key is needed. Metadata extraction uses the same local Qwen3-32B by default
(`config.yaml → api.llm_backend: "llamacpp"`). Groq remains available as an optional backend
(`llm_backend: "groq"`, key in a local `.secrets/secrets.yaml`).

---

## Running the pipeline

```bash
# 1. Metadata extraction
python -m src.meta_builder                     # all PDFs in data/raw/
python -m src.meta_builder --no-llm            # CrossRef + Entrez only, no LLM

# 2. Document parsing (Docling)
python -m src.extract                           # all PDFs
python -m src.extract --pdf data/raw/my_paper.pdf --force

# 3. Figure captioning (optional; output excluded from the live corpus, see below)
python -m src.caption

# 4. Chunking
python -m src.chunk

# 5. Indexing (dense FAISS + sparse BM25)
python -m src.embed
python -m src.embed --dense-only                # rebuild FAISS only, e.g. after a model change
# re-run embed after any chunk.py change (there is no automatic staleness check)

# 6. Sanity check the built index
python -m src.verify

# 7. Retrieve passages only (no LLM)
python -m src.retrieve --query "What is the ORR for T-DXd in HER2-low breast cancer?" --mode hybrid --top-k 5

# 8. Full grounded answer (retrieve → rerank → safety net → generate → cite)  [needs GPU]
python -m src.answer --query "What is the ORR for T-DXd in HER2-low breast cancer?"
```

### Live web interface

```bash
# on the GPU box, from the repo root; the box has no internet, so load models from the local cache
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m web.app     # port 8050 (or --port / PORT)  [needs GPU]

python -m web.build_viewer       # build a static offline answer viewer (writes web/demo_viewer.html)
```

Open `http://<box-ip>:8050/` from a machine on the same network (the box has no JupyterLab port proxy). Each
question is answered independently. Every answer shows its sources with the paper title, journal, year and a DOI
link, plus a per-claim faithfulness verdict listing the papers each claim cites. Opening the DOI links needs
internet on the viewing machine; four documents have no reliable DOI and are shown without a link.

---

## Retrieval configuration

Set in `config.yaml → retrieval`, tuned against `eval/gold.jsonl`:

| Setting | Value | Notes |
|---|---|---|
| `mode` | `hybrid` | `dense` / `hybrid` (weighted score fusion) / `rrf` (reciprocal rank fusion) |
| `candidate_pool` | 50 | results each of dense/sparse pulls before fusion and reranking |
| `hybrid_alpha` | 0.5 | weight on the dense score; sparse gets `1 - hybrid_alpha` |
| `rrf_k` | 60 | RRF rank-damping constant |
| `max_per_doc` | 5 | diversity cap, so the largest document cannot dominate results |
| `confidence_threshold` | 0.647 | dense-mode cosine cutoff, diagnostic only |

Reranker (`config.yaml → reranker`): bge-reranker-v2-m3 over the 50-candidate pool, with a safety net that keeps
the retrieval top-5 even if reranking would drop them.

Generation (`config.yaml → llm`): Qwen3-32B (`Qwen_Qwen3-32B-Q6_K.gguf`) via llama-cpp-python, `n_ctx` 8192,
`max_tokens` 768, temperature 0.

Embedding model (`config.yaml → embedding`): MedCPT (`ncbi/MedCPT-Query-Encoder` + `ncbi/MedCPT-Article-Encoder`),
an asymmetric dual-encoder chosen after a full comparison against BGE-base, BGE-M3, and PubMedBERT. All four
candidates remain independently rebuildable under `eval/compare-embedding-models/`.

---

## Evaluation

```bash
# Retrieval (gold set)
python -m eval.eval_retrieval                           # all modes
python -m eval.eval_retrieval --mode hybrid --by-type   # split by query type
python -m eval.eval_retrieval --sweep hybrid_alpha      # parameter sweep
python -m eval.threshold_calibration

# Reranker comparison
python -m eval.compare_rerankers --reranker bge-v2-m3
python -m eval.compare_rerankers --summary

# End-to-end answers (gold set)  [needs GPU to generate]
python -m eval.eval_answers                             # generate + score
python -m eval.eval_answers --metrics-only              # recompute from saved answers
python -m eval.run_ablation                             # ablation ladder (safety net on/off, etc.)

# Faithfulness check (CPU)
python -m src.verify_answer --answers eval/answers_gold_47docs_safetynet.jsonl \
    --chunks data/chunks/chunks.jsonl --verify

# 4-model generation head-to-head  [needs GPU]
python -m eval.build_harness_inputs
python -m eval.answer_harness --model-path /path/to/model.gguf --name <short-name>

# 5-system comparison (ours vs naive-RAG, Astute RAG, Self-RAG, closed-book)
python -m eval.run_naive_rag
python -m eval.run_closed_book
python -m eval.run_astute_rag
python -m eval.run_selfrag
python -m eval.compare_systems                          # grade them side by side (CPU)

# Demo bank (abstention stress test + latency)  [needs GPU]
python -m eval.run_demo_bank
```

---

## meta.json schema

```json
{
  "doc_id":            "monaleesa2_subanalysis_2018",
  "title":             "Ribociclib plus letrozole ...",
  "pub_year":          2018,
  "source_type":       "rct",
  "journal":           "Breast Cancer Research and Treatment",
  "doi":               "10.1007/s10549-017-4518-8",
  "cancer_type":       "Breast",
  "cancer_subtype":    ["HR+", "HER2-"],
  "drug_focus":        ["ribociclib", "letrozole"],
  "drug_class":        "CDK4/6 inhibitor",
  "_needs_review":     false,
  "_conflicts":        []
}
```

Offline ground truth always wins over the LLM; disagreements are logged in `_conflicts`, never silently
overwritten. Once `_needs_review: false` is set, a re-run will not overwrite that file.

---

## LLM backends

| Role | Model | Where |
|---|---|---|
| Answer generation (stage 8) | Qwen3-32B, Q6_K GGUF | local, llama-cpp-python, GPU |
| Metadata extraction (stage 1 only) | Qwen3-32B (default), or Groq `llama-3.1-8b-instant` (optional) | local by default; one call per document, never at query time |

Metadata extraction is the only step that can reach outside the machine: it looks documents up in CrossRef and
PubMed (skip with `--no-crossref --no-entrez`), and calls Groq only if that backend is chosen. It runs once per
document, so it does not compromise the offline design of retrieval, generation, or verification.

---

## Known limitations

- **Figure captions are excluded from the live corpus.** The captioning pipeline (`caption.py`) runs, but
  confirmed fabrications (invented drug names, invented statistics, one caption describing a different disease)
  were found during gold-set construction, so its output is kept out of the searchable corpus.
- **Self-RAG runs on a Llama-2-7B checkpoint**, not our 32B model, because its method is trained into its
  weights. The comparison reports method plus model, with the size gap stated as a caveat.
- **No staleness check** between `chunks.jsonl` and the built indexes. Re-run `embed.py` after any `chunk.py`
  change.

---

## Project structure

```
Oncology Agent/
├── config.yaml                     # pipeline config (no secrets)
├── requirements.txt
├── README.md
├── src/
│   ├── meta_builder.py             # [1] metadata extraction
│   ├── extract.py                  # [2] PDF → structured markdown (Docling)
│   ├── caption.py                  # [3] figure captioning (excluded from live corpus)
│   ├── chunk.py                    # [4] header-aware chunking
│   ├── embed.py                    # [5] FAISS + BM25 index build
│   ├── retrieve.py                 # [6] hybrid retrieval
│   ├── rerank.py                   # [7] cross-encoder reranker + safety net
│   ├── prompt.py                   # grounding prompt assembly
│   ├── answer.py                   # [8] end-to-end grounded answer
│   ├── verify_answer.py            # [9] deterministic faithfulness check
│   ├── verify.py                   # 4-check index sanity suite
│   └── compare_index_types.py      # IndexFlatIP vs IndexHNSWFlat measurement tool
├── eval/
│   ├── gold.jsonl                  # 109-entry hand-verified gold set
│   ├── heldout.jsonl               # 30-query blind held-out set
│   ├── demo_bank.jsonl             # 36-query abstention stress test (with saved answers)
│   ├── review_gold.py              # gold-set review helper
│   ├── revalidate_gold.py          # re-check gold chunk ids after a re-chunk
│   ├── browse_chunks.py            # inspect chunks while labelling
│   ├── eval_retrieval.py           # retrieval metrics + sweeps
│   ├── eval_answers.py             # end-to-end answer eval
│   ├── compare_rerankers.py        # reranker comparison
│   ├── run_ablation.py             # ablation ladder
│   ├── answer_harness.py           # multi-model generation harness
│   ├── build_harness_inputs.py     # fixed passage set for the harness
│   ├── build_harness_inputs_natural.py  # harness inputs with natural-language queries
│   ├── run_naive_rag.py            # comparison: naive RAG control
│   ├── run_closed_book.py          # comparison: no-retrieval floor
│   ├── run_astute_rag.py           # comparison: Astute RAG
│   ├── run_selfrag.py              # comparison: Self-RAG
│   ├── compare_systems.py          # side-by-side grading of all systems
│   ├── run_demo_bank.py            # abstention stress test + latency
│   ├── threshold_calibration.py    # confidence-threshold calibration
│   └── compare-embedding-models/   # bge_base/, pubmedbert/, bge_m3/, medcpt/
├── web/
│   ├── app.py                      # single-turn chat UI (Flask)
│   ├── build_viewer.py             # builds the static offline answer viewer (demo_viewer.html, not tracked)
│   └── static/                     # UI assets
├── data/
│   ├── raw/                        # source PDFs (gitignored)
│   ├── extracted/<doc_id>/         # parsed markdown, figures, meta.json
│   └── chunks/chunks.jsonl         # final indexed chunks (all of data/ is gitignored)
└── index/                          # faiss.index, bm25.pkl, id maps (gitignored)
```
