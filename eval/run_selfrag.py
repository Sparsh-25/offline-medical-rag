"""
run_selfrag.py — Route B: run the Self-RAG paper-original model on OUR questions + OUR passages.

Why this exists (decisions / state.md 2026-12-01): we cannot put our number next to Self-RAG's
published benchmark number (different corpus, task format, grader). The honest head-to-head is to
run Self-RAG's RELEASED model on the IDENTICAL questions and the IDENTICAL retrieved passages our
own full pipeline saw, then grade BOTH with our own deterministic checker (src.verify_answer). This
file produces the Self-RAG answers; eval/compare_systems.py does the side-by-side.

Self-RAG's self-reflection is trained into its Llama-2 checkpoint, so it can only be run as its own
model (selfrag/selfrag_llama2_7b) — there is no Qwen3 Self-RAG. That means the Self-RAG row uses a
7B base while our pipeline uses Qwen3-32B; this model-size gap is a CONFOUND we name explicitly, we
do not hide it. The clean reading is "a general self-reflective RAG, given our same oncology
passages, vs our domain pipeline + deterministic check", not "we beat SOTA".

How passages are fed: the model's own prompt format accepts pre-retrieved text
(`### Instruction:\n{q}\n\n### Response:\n[Retrieval]<paragraph>{passages}</paragraph>`), which is
exactly how Self-RAG's released eval consumes provided contexts. We give it the SAME chunks our full
pipeline used (read from answers_gold_47docs_safetynet.jsonl's retrieved_chunk_ids), concatenated, so
both systems reason over identical evidence.

Output is written in the SAME row shape as eval_answers.py (query_id, answer, retrieved_chunk_ids,
abstained, ...), so src.verify_answer grades it unchanged. Self-RAG emits no [SOURCE n] citations, so
verify_answer checks each of its claims against the FULL passage set — lenient toward Self-RAG, which
only strengthens our result if we still come out more faithful.

Runs on the GPU box via transformers (NOT vLLM — a 7B in fp16 fits the 40GB slice, ~100 questions is
fast enough, and transformers is already installed for MedCPT/the reranker, so no new dependency and
no vLLM<->torch-2.4 conflict). The heavy imports are deferred so this file imports on a plain machine.

Usage (on the box, from the project root, after downloading the model):
    python -m eval.run_selfrag                       # all queries -> eval/answers_selfrag.jsonl
    python -m eval.run_selfrag --limit 3             # smoke test
    python -m eval.run_selfrag --metrics-only        # recompute the quick metrics from saved answers
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NO_EVIDENCE = "The provided sources do not contain enough information to answer this question."

_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
# Default evidence source: the answers our FULL pipeline produced — its retrieved_chunk_ids are the
# exact passages we feed Self-RAG, so the comparison is on identical evidence.
PASSAGES_FILE = EVAL_DIR / "answers_gold_47docs_safetynet.jsonl"
CHUNKS = _ROOT / "data" / "chunks" / "chunks.jsonl"
OUT_PATH = EVAL_DIR / "answers_selfrag.jsonl"
DEFAULT_MODEL = "selfrag/selfrag_llama2_7b"

# Self-RAG reflection control tokens + the <paragraph> tags. We strip these from the decoded output so
# the stored `answer` is clean prose our checker can grade. (skip_special_tokens usually drops them
# too; this is a belt-and-suspenders in case they are not registered as special in the tokenizer.)
_SELFRAG_CTRL = re.compile(
    r"\[(?:No\s+)?Retrieval\]|\[Continue to Use Evidence\]|\[(?:Ir)?relevant\]|"
    r"\[(?:Fully|Partially) supported\]|\[No support[^\]]*\]|\[Utility:\s*\d\]|</?paragraph>",
    re.IGNORECASE,
)


def load_chunk_texts() -> dict[str, str]:
    texts = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            texts[r["chunk_id"]] = r.get("chunk_text", "")
    return texts


def load_inputs() -> list[dict]:
    """Per-query evidence from our full-pipeline answers file (the identical passages it saw)."""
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


def build_prompt(query: str, passages_text: str) -> str:
    """Self-RAG's released prompt format with provided passages (forces the [Retrieval] path)."""
    return (f"### Instruction:\n{query}\n\n### Response:\n"
            f"[Retrieval]<paragraph>{passages_text}</paragraph>")


def clean_answer(decoded: str) -> str:
    """Strip Self-RAG control tokens / paragraph tags and tidy whitespace."""
    text = _SELFRAG_CTRL.sub(" ", decoded)
    text = text.replace("<s>", " ").replace("</s>", " ")
    return re.sub(r"\s+", " ", text).strip()


# --- model (deferred heavy imports so this file imports without torch) -------------------
_model = None
_tok = None


def load_model(model_name: str):
    global _model, _tok
    if _model is not None:
        return _model, _tok
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading {model_name} ...", flush=True)
    _tok = AutoTokenizer.from_pretrained(model_name)
    _model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto",
    )
    _model.eval()
    return _model, _tok


def generate(model_name: str, prompt: str, max_new_tokens: int = 512) -> str:
    import torch
    model, tok = load_model(model_name)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # greedy, deterministic
    # decode only the newly generated tokens (skip the prompt)
    gen = out[0][inputs["input_ids"].shape[1]:]
    decoded = tok.decode(gen, skip_special_tokens=False)
    return clean_answer(decoded)


def run_generation(model_name: str, limit: int | None):
    chunk_texts = load_chunk_texts()
    inputs = load_inputs()
    done = load_done()
    todo = [r for r in inputs if r["query_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"queries: {len(inputs)} | done: {len(done)} | to run now: {len(todo)}  (model: {model_name})")

    with OUT_PATH.open("a", encoding="utf-8") as f:
        for i, src in enumerate(todo, start=1):
            seen = src.get("retrieved_chunk_ids", [])
            passages = "\n\n".join(chunk_texts.get(cid, "") for cid in seen)
            print(f"[{i}/{len(todo)}] {src['query_id']} ({src.get('query_type')}) ...", flush=True)
            ans = generate(model_name, build_prompt(src["query"], passages))
            row = {
                "query_id":            src["query_id"],
                "query_type":          src.get("query_type"),
                "answerable":          src.get("answerable"),
                "query":               src["query"],
                "gold_notes":          src.get("gold_notes", ""),
                "gold_chunk_ids":      src.get("gold_chunk_ids", []),
                "retrieved_chunk_ids": seen,                       # identical evidence to our full system
                "retrieval_hit":       src.get("retrieval_hit"),   # carried over (same passages)
                "abstained":           ans.strip() == NO_EVIDENCE, # Self-RAG won't emit it -> ~always False
                "answer":              ans,
                "model":               model_name,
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
    print("SELF-RAG (paper original) — quick behaviour metrics")
    print("=" * 60)
    print(f"answerables answered:             {answered}/{len(ans)}")
    print(f"negatives answered (not refused): {answered_neg}/{len(neg)}")
    print("Faithfulness vs our pipeline: run")
    print(f"  python -m src.verify_answer --answers eval/{OUT_PATH.name} "
          f"--chunks data/chunks/chunks.jsonl --verify --verdicts-out eval/verdicts_selfrag.jsonl")
    print("then eval/compare_systems.py for the side-by-side table.")


def main():
    p = argparse.ArgumentParser(description="Run Self-RAG on our questions + our passages (Route B).")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--limit", type=int, default=None, help="First N queries (smoke test)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--out", default="answers_selfrag.jsonl", help="Output filename in eval/")
    p.add_argument("--passages", default="answers_gold_47docs_safetynet.jsonl",
                   help="Answers file in eval/ whose retrieved_chunk_ids define the passages fed to "
                        "Self-RAG (e.g. answers_heldout.jsonl to run the held-out set)")
    args = p.parse_args()

    global OUT_PATH, PASSAGES_FILE
    OUT_PATH = EVAL_DIR / args.out
    PASSAGES_FILE = EVAL_DIR / args.passages

    if args.metrics_only:
        print_metrics()
    else:
        run_generation(args.model, args.limit)
        print_metrics()


if __name__ == "__main__":
    main()
