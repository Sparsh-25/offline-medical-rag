"""
run_astute_rag.py — comparison system B: Astute RAG (Wang et al., ACL 2025) on OUR model + OUR passages.

Paper: "Astute RAG: Overcoming Imperfect Retrieval Augmentation and Knowledge Conflicts for Large
Language Models", Wang, Fang, Zhang, Yang, Mao, Prakash, Ponomareva, Mirzasoleiman, Nahum-Shani, Zhu,
Li, Das. ACL 2025 (arXiv:2410.07176). Astute RAG is a TRAINING-FREE, black-box prompting method, so it
is reproduced faithfully by running its published prompts on our own Qwen3-32B — no checkpoint, no
training, and (unlike Self-RAG's 7B) no model-size confound. The prompt templates in P_GEN / P_CON /
P_ANS below are quoted VERBATIM from the paper's Appendix A; only the paper's own placeholders
({question}, {context}, {context_init}) are substituted. See state.md / decisions.md for the research log.

Algorithm 1 (restated), default hyperparameters t=1, m_hat=1 ("By default, we set t=1 and m_hat=1"):
  1. Adaptive internal knowledge: I = M(P_GEN, q), up to m_hat generated "documents" (may say "I don't know").
  2. Combine with the retrieved external passages E, with source labels: D0 = E (+ I), each document
     numbered and labelled "external retrieval" or "memory".
  3. t == 1: a = M(P_ANS, q, D0)      -> P_ANS does Step1 consolidate / Step2 per-group answer+confidence
                                          / Step3 select, emitting the final answer inside <ANSWER>..</ANSWER>.
     t  > 1: iteratively consolidate with P_CON for t-1 rounds, then a = M(P_ANS, q, D0, consolidated).

Reproduction choices (state.md 2026-12-02):
  * Passages fed = our FULL pipeline's retrieved_chunk_ids (read from a passages file, like run_selfrag),
    so naive-RAG, Astute RAG, and our pipeline share identical model + identical evidence; only the
    METHOD differs. Qwen3-32B's 8192 window takes the full retrieved set (no top-3 budget — that was only
    Self-RAG's 4096 constraint).
  * Decoding temperature 0 matches the paper. Max output tokens is raised from the paper's 1024 to 2048:
    Qwen3-32B writes more verbose Step-1/Step-2 consolidation than the paper's Claude/Gemini and otherwise
    truncates before reaching the Step-3 <ANSWER> tag. This lets the method COMPLETE; it does not change
    the method. We also append Qwen3's /no_think switch and strip <think> blocks (the paper used
    Claude/Gemini) — a platform adaptation, not a method change. (has_answer_tag flags any row that still
    truncates, so a larger --max-tokens can be used if needed.)
  * We do NOT inject our NO_EVIDENCE abstention sentence — Astute RAG is kept faithful; whatever it does
    on the negatives is reported (its negatives' raw output is read by hand, as for Self-RAG).

Output row shape matches eval_answers.py so src.verify_answer grades it unchanged; Astute RAG emits no
[SOURCE n] citations, so each claim is checked against the FULL passage set (lenient, same as the other
non-ours systems). The full p_ans text is kept in raw_answer and the generated internal knowledge in
internal_knowledge, for inspection.

Runs on the GPU box (needs llama-cpp-python + the GGUF model, via src.answer.load_llm).

Usage (on the box, from the project root):
    python -m eval.run_astute_rag --passages answers_heldout.jsonl --out answers_heldout_astute.jsonl
    python -m eval.run_astute_rag --limit 3                 # smoke test (check each has an <ANSWER> tag)
    python -m eval.run_astute_rag --t 2 --m-hat 1           # the iterative-consolidation variant
    python -m eval.run_astute_rag --metrics-only
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from src.answer import load_llm, NO_EVIDENCE

_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
LLM_CFG = yaml.safe_load((_ROOT / "config.yaml").read_text())["llm"]

PASSAGES_FILE = EVAL_DIR / "answers_gold_47docs_safetynet.jsonl"
CHUNKS = _ROOT / "data" / "chunks" / "chunks.jsonl"
OUT_PATH = EVAL_DIR / "answers_astute.jsonl"

# --- Prompt templates, VERBATIM from Astute RAG Appendix A (arXiv:2410.07176). Do not reword. --------
# Placeholders {question}, {context_init}, {context_last}, {context} are filled by _fill() (str.replace,
# not str.format, so literal braces in passage text can never break substitution).
P_GEN = """Generate a document that provides accurate and relevant information to answer the given question. If the information is unclear or uncertain, explicitly state 'I don't know' to avoid any hallucinations.

Question: {question} Document:"""

P_CON = """Task: Consolidate information from both your own memorized documents and externally retrieved documents in response to the given question.

* For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
* For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
* Exclude any information irrelevant to the query.
For each new document created, clearly indicate:
* Whether the source was from memory or an external retrieval.
* The original document numbers for transparency.

Initial Context: {context_init}
Last Context: {context_last}
Question: {question}
New Context:"""

P_ANS = """Task: Answer a given question using the consolidated information from both your own memorized documents and externally retrieved documents.

Step 1: Consolidate information
* For documents that provide consistent information, cluster them together and summarize the key details into a single, concise document.
* For documents with conflicting information, separate them into distinct documents, ensuring each captures the unique perspective or data.
* Exclude any information irrelevant to the query.
For each new document created, clearly indicate:
* Whether the source was from memory or an external retrieval.
* The original document numbers for transparency.

Step 2: Propose Answers and Assign Confidence
For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.

Step 3: Select the Final Answer
After evaluating all groups, select the most accurate and well-supported answer.
Highlight your exact answer within <ANSWER> your answer </ANSWER>.

Initial Context: {context_init}
{consolidated}Question: {question}
Answer:"""

# Tolerant of <ANSWER>..</ANSWER> and the <<ANSWER>>..<</ANSWER>> rendering some copies show.
_ANSWER_RE = re.compile(r"<+\s*ANSWER\s*>+(.*?)<+\s*/\s*ANSWER\s*>+", re.DOTALL | re.IGNORECASE)


def _fill(template: str, **vals) -> str:
    """Substitute {placeholders} by exact-string replacement (passage text may contain literal braces)."""
    out = template
    for k, v in vals.items():
        out = out.replace("{" + k + "}", v)
    return out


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


def _complete(prompt_text: str, max_tokens: int) -> str:
    """One LLM call with an Astute RAG prompt as the (single) user turn; strip Qwen3 reasoning."""
    user = prompt_text
    if LLM_CFG.get("no_think", False):
        user += "\n\n/no_think"
    out = load_llm().create_chat_completion(
        messages=[{"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=LLM_CFG.get("temperature", 0.0),   # paper: temperature 0
    )
    text = out["choices"][0]["message"]["content"].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def build_context(passages: list[str], internals: list[str]) -> str:
    """D0: retrieved (external) docs then generated (memory) docs, numbered and source-labelled."""
    docs, n = [], 0
    for text in passages:
        n += 1
        docs.append(f"Document {n} (external retrieval): {text}")
    for text in internals:
        n += 1
        docs.append(f"Document {n} (memory): {text}")
    return "\n\n".join(docs)


def astute_answer(query: str, passages: list[str], t: int, m_hat: int, max_tokens: int) -> dict:
    """Run Astute RAG for one query. Returns answer, full raw p_ans text, the internal knowledge,
    and whether an <ANSWER> tag was found."""
    # Stage 1: adaptive internal knowledge generation (m_hat documents).
    internals = [_complete(_fill(P_GEN, question=query), max_tokens) for _ in range(m_hat)]
    d0 = build_context(passages, internals)

    # Stages 2-3: consolidate (iteratively if t>1), then finalize the answer.
    if t <= 1:
        raw = _complete(_fill(P_ANS, context_init=d0, consolidated="", question=query), max_tokens)
    else:
        last = d0
        for _ in range(t - 1):
            last = _complete(_fill(P_CON, context_init=d0, context_last=last, question=query), max_tokens)
        raw = _complete(
            _fill(P_ANS, context_init=d0, consolidated=f"Consolidated Context: {last}\n", question=query),
            max_tokens,
        )

    m = _ANSWER_RE.search(raw)
    answer = m.group(1).strip() if m else raw.strip()   # fall back to full text if the tag is missing
    return {"answer": answer, "raw": raw, "internals": internals, "has_answer_tag": bool(m)}


def run_generation(limit: int | None, t: int, m_hat: int, max_tokens: int):
    chunk_texts = load_chunk_texts()
    inputs = load_inputs()
    done = load_done()
    todo = [r for r in inputs if r["query_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"queries: {len(inputs)} | done: {len(done)} | to run now: {len(todo)}  "
          f"(Astute RAG t={t}, m_hat={m_hat}, max_tokens={max_tokens})")

    with OUT_PATH.open("a", encoding="utf-8") as f:
        for i, src in enumerate(todo, start=1):
            seen = src.get("retrieved_chunk_ids", [])
            passages = [chunk_texts.get(cid, "") for cid in seen]
            print(f"[{i}/{len(todo)}] {src['query_id']} ({src.get('query_type')}) ...", flush=True)
            res = astute_answer(src["query"], passages, t=t, m_hat=m_hat, max_tokens=max_tokens)
            row = {
                "query_id":            src["query_id"],
                "query_type":          src.get("query_type"),
                "answerable":          src.get("answerable"),
                "query":               src["query"],
                "gold_notes":          src.get("gold_notes", ""),
                "gold_chunk_ids":      src.get("gold_chunk_ids", []),
                "retrieved_chunk_ids": seen,                       # identical evidence to our full system
                "retrieval_hit":       src.get("retrieval_hit"),
                "abstained":           res["answer"].strip() == NO_EVIDENCE,   # not instructed to emit it
                "answer":              res["answer"],
                "raw_answer":          res["raw"],                 # full p_ans text (consolidation + answer)
                "internal_knowledge":  res["internals"],           # p_gen output(s)
                "has_answer_tag":      res["has_answer_tag"],       # False => no <ANSWER> tag (check truncation)
                "astute_t":            t,
                "astute_m_hat":        m_hat,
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
    no_tag = sum(1 for r in rows if not r.get("has_answer_tag", True))
    print("\n" + "=" * 60)
    print("ASTUTE RAG (our Qwen3-32B, paper prompts, same passages) — quick metrics")
    print("=" * 60)
    print(f"answerables answered:             {answered}/{len(ans)}")
    print(f"negatives answered (not refused): {answered_neg}/{len(neg)}")
    if no_tag:
        print(f"WARNING: {no_tag} answers had NO <ANSWER> tag (likely max-tokens truncation) — "
              f"re-run those with a larger --max-tokens.")
    print("Faithfulness vs our pipeline: run")
    print(f"  python -m src.verify_answer --answers eval/{OUT_PATH.name} "
          f"--chunks data/chunks/chunks.jsonl --verify --verdicts-out eval/verdicts_astute.jsonl")
    print("then eval/compare_systems.py for the side-by-side table.")


def main():
    p = argparse.ArgumentParser(description="Run Astute RAG (ACL 2025) on our model + our passages (comparison B).")
    p.add_argument("--limit", type=int, default=None, help="First N queries (smoke test)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--out", default="answers_astute.jsonl", help="Output filename in eval/")
    p.add_argument("--passages", default="answers_gold_47docs_safetynet.jsonl",
                   help="Answers file in eval/ whose retrieved_chunk_ids define the passages fed to "
                        "Astute RAG (e.g. answers_heldout.jsonl for the held-out set)")
    p.add_argument("--t", type=int, default=1, help="Consolidation iterations (paper default 1)")
    p.add_argument("--m-hat", type=int, default=1, help="Max generated internal passages (paper default 1)")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="Max output tokens per call. Paper uses 1024; raised to 2048 for Qwen3-32B, which "
                        "writes more verbose Step-1/Step-2 text and otherwise truncates before the Step-3 "
                        "<ANSWER> tag. Lets the method complete; does not change it.")
    args = p.parse_args()

    global OUT_PATH, PASSAGES_FILE
    OUT_PATH = EVAL_DIR / args.out
    PASSAGES_FILE = EVAL_DIR / args.passages

    if args.metrics_only:
        print_metrics()
    else:
        run_generation(args.limit, t=args.t, m_hat=args.m_hat, max_tokens=args.max_tokens)
        print_metrics()


if __name__ == "__main__":
    main()
