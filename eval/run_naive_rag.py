"""
run_naive_rag.py — comparison system A: naive RAG on OUR model + OUR passages.

Why this exists (decisions / state.md 2026-12-02): the Self-RAG comparison has a model-size
confound (7B vs our 32B). This baseline removes it entirely. It runs the SAME Qwen3-32B our full
pipeline uses, on the SAME retrieved passages our full pipeline saw, but with a GENERIC
"answer from the context" prompt (src.prompt.build_naive_rag_messages): no grounding rule, no
[SOURCE n] citation rule, no abstention sentence, no safety-net. Holding the model and the passages
fixed and changing ONLY the method makes the gap between this and our full system a PURE method delta:
it answers the "is your result just a bigger model?" objection — no, the same big model with a generic
prompt still fails to abstain / is less faithful.

Evidence is read per-query from a passages file (default the gold full-pipeline answers) + chunks.jsonl,
exactly like eval/run_selfrag.py, so naive-RAG, Self-RAG, and our pipeline all reason over the identical
retrieved set (our full pipeline's retrieved_chunk_ids). Unlike Self-RAG (4096 window, budgeted to top-3)
this runs on Qwen3-32B's 8192 window, so it gets the FULL retrieved set — same as our own pipeline.

Output is written in the SAME row shape as eval_answers.py, so src.verify_answer grades it unchanged.
Like Self-RAG, naive-RAG emits no [SOURCE n] citations, so verify_answer checks each claim against the
FULL passage set (lenient, same treatment as the other non-ours systems).

Runs on the GPU box (needs llama-cpp-python + the GGUF model, via src.answer.load_llm).

Usage (on the box, from the project root):
    python -m eval.run_naive_rag --passages answers_heldout.jsonl --out answers_heldout_naive.jsonl
    python -m eval.run_naive_rag --limit 3        # smoke test
    python -m eval.run_naive_rag --metrics-only
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from src.answer import load_llm, NO_EVIDENCE
from src.prompt import build_naive_rag_messages

_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
LLM_CFG = yaml.safe_load((_ROOT / "config.yaml").read_text())["llm"]

PASSAGES_FILE = EVAL_DIR / "answers_gold_47docs_safetynet.jsonl"
CHUNKS = _ROOT / "data" / "chunks" / "chunks.jsonl"
OUT_PATH = EVAL_DIR / "answers_naive.jsonl"


def load_chunk_texts() -> dict[str, str]:
    texts = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            texts[r["chunk_id"]] = r.get("chunk_text", "")
    return texts


def load_inputs() -> list[dict]:
    return [json.loads(l) for l in PASSAGES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done() -> dict:
    if not OUT_PATH.exists():
        return {}
    done = {}
    for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done[r["query_id"]] = r
    return done


def generate(query: str, passages: list[str]) -> str:
    """One naive-RAG generation: same model + decoding params as the real pipeline, generic prompt."""
    messages = build_naive_rag_messages(query, passages, no_think=LLM_CFG.get("no_think", False))
    out = load_llm().create_chat_completion(
        messages=messages,
        max_tokens=LLM_CFG.get("max_tokens", 768),
        temperature=LLM_CFG.get("temperature", 0.0),
    )
    text = out["choices"][0]["message"]["content"].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()   # strip Qwen3 reasoning


def run_generation(limit: int | None):
    chunk_texts = load_chunk_texts()
    inputs = load_inputs()
    done = load_done()
    todo = [r for r in inputs if r["query_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"queries: {len(inputs)} | done: {len(done)} | to run now: {len(todo)}")

    with OUT_PATH.open("a", encoding="utf-8") as f:
        for i, src in enumerate(todo, start=1):
            seen = src.get("retrieved_chunk_ids", [])
            passages = [chunk_texts.get(cid, "") for cid in seen]
            print(f"[{i}/{len(todo)}] {src['query_id']} ({src.get('query_type')}) ...", flush=True)
            ans = generate(src["query"], passages)
            row = {
                "query_id":            src["query_id"],
                "query_type":          src.get("query_type"),
                "answerable":          src.get("answerable"),
                "query":               src["query"],
                "gold_notes":          src.get("gold_notes", ""),
                "gold_chunk_ids":      src.get("gold_chunk_ids", []),
                "retrieved_chunk_ids": seen,                       # identical evidence to our full system
                "retrieval_hit":       src.get("retrieval_hit"),
                "abstained":           ans.strip() == NO_EVIDENCE, # generic prompt -> not instructed to emit it
                "answer":              ans,
                "model":               LLM_CFG.get("model_path", "qwen3-32b"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"\nSaved -> {OUT_PATH}")


def print_metrics():
    rows = list(load_done().values())
    if not rows:
        print("No answers saved yet.")
        return
    ans = [r for r in rows if r.get("answerable")]
    neg = [r for r in rows if not r.get("answerable")]
    answered = sum(1 for r in ans if not r.get("abstained"))
    answered_neg = sum(1 for r in neg if not r.get("abstained"))
    print("\n" + "=" * 60)
    print("NAIVE-RAG (our Qwen3-32B, generic prompt, same passages) — quick metrics")
    print("=" * 60)
    print(f"answerables answered:             {answered}/{len(ans)}")
    print(f"negatives answered (not refused): {answered_neg}/{len(neg)}")
    print("Faithfulness vs our pipeline: run")
    print(f"  python -m src.verify_answer --answers eval/{OUT_PATH.name} "
          f"--chunks data/chunks/chunks.jsonl --verify --verdicts-out eval/verdicts_naive.jsonl")
    print("then eval/compare_systems.py for the side-by-side table.")


def main():
    p = argparse.ArgumentParser(description="Run naive RAG on our model + our passages (comparison A).")
    p.add_argument("--limit", type=int, default=None, help="First N queries (smoke test)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--out", default="answers_naive.jsonl", help="Output filename in eval/")
    p.add_argument("--passages", default="answers_gold_47docs_safetynet.jsonl",
                   help="Answers file in eval/ whose retrieved_chunk_ids define the passages fed to "
                        "naive-RAG (e.g. answers_heldout.jsonl for the held-out set)")
    args = p.parse_args()

    global OUT_PATH, PASSAGES_FILE
    OUT_PATH = EVAL_DIR / args.out
    PASSAGES_FILE = EVAL_DIR / args.passages

    if args.metrics_only:
        print_metrics()
    else:
        run_generation(args.limit)
        print_metrics()


if __name__ == "__main__":
    main()
