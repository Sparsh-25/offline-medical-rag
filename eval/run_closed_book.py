"""
run_closed_book.py — the closed-book (no-retrieval) baseline: the floor of the ablation ladder.

This runs eval/gold.jsonl through the SAME model (Qwen3-32B via src.answer.load_llm) with NO
retrieval and a permissive prompt (src.prompt.build_closed_book_messages), so the model answers
purely from its own knowledge. It is the "LLM alone, no retrieval" rung named in
eval/RUN_CHECKLIST.txt (Layer 2, rung a), and it sits directly under the run_ablation.py ladder:

    closed-book            no retrieval, own knowledge          <- this file (the floor)
    dense                  dense retrieval only
    hybrid                 dense + BM25, no reranker
    hybrid+rerank          + cross-encoder reranker
    hybrid+rerank+net      + retrieval safety net (full system)

What this baseline shows, measurably and fairly (same questions, same model):
  - On the NEGATIVES (answerable=False — questions our corpus cannot support): the grounded
    system abstains; closed-book answers them anyway. The count of negatives it answers instead
    of refusing is the safety gap, and it is the headline comparison this script prints.
  - On the ANSWERABLES: it produces fluent answers from memory. Whether those match our corpus
    is read by hand (--show), the same honesty rule as eval_answers.py: offline we have no
    trustworthy judge model, so answer correctness is not auto-graded.

Not auto-graded here, on purpose: closed-book answers cite no sources, so the deterministic
faithfulness check (src.verify_answer) has nothing to check them against and would trivially
flag everything as unsupported. That number would be tautological, so we do not report it; the
faithfulness comparison stays within the retrieval rungs (see RUN_CHECKLIST.txt).

Rows are written in the SAME shape as eval_answers.py (sources=[], retrieval_hit=null) so the
file is uniform with the other answer files and nothing downstream has to special-case it.

This runs on the GPU box (needs llama-cpp-python + the GGUF model, via src.answer.load_llm).

Usage (from the project root):
    python -m eval.run_closed_book                 # generate for all gold queries, then metrics
    python -m eval.run_closed_book --metrics-only   # recompute metrics from the saved answers
    python -m eval.run_closed_book --show           # print each answer + gold, for manual reading
    python -m eval.run_closed_book --limit 5        # generate only the first 5 (smoke test)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from src.answer import load_llm, NO_EVIDENCE
from src.prompt import build_closed_book_messages

_ROOT = Path(__file__).resolve().parent.parent
LLM_CFG = yaml.safe_load((_ROOT / "config.yaml").read_text())["llm"]

GOLD_PATH = Path(__file__).parent / "gold.jsonl"
OUT_PATH = Path(__file__).parent / "answers_closed_book.jsonl"


def load_gold():
    return [json.loads(l) for l in GOLD_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_done():
    """Saved answers keyed by query_id, for resuming (the 32B is slow)."""
    if not OUT_PATH.exists():
        return {}
    done = {}
    for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done[row["query_id"]] = row
    return done


def is_abstention(text: str) -> bool:
    return text.strip() == NO_EVIDENCE


def answer_closed_book(query: str) -> str:
    """One closed-book generation: same model and decoding params as the real pipeline, no sources."""
    messages = build_closed_book_messages(query, no_think=LLM_CFG.get("no_think", False))
    out = load_llm().create_chat_completion(
        messages=messages,
        max_tokens=LLM_CFG.get("max_tokens", 768),
        temperature=LLM_CFG.get("temperature", 0.0),
    )
    text = out["choices"][0]["message"]["content"].strip()
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()   # strip Qwen3 reasoning


def evaluate_one(entry: dict) -> dict:
    """Generate a closed-book answer and record it in the eval_answers row shape."""
    text = answer_closed_book(entry["query"])
    return {
        "query_id":            entry["query_id"],
        "query_type":          entry["query_type"],
        "answerable":          entry["answerable"],
        "query":               entry["query"],
        "gold_notes":          entry.get("notes", ""),
        "gold_chunk_ids":      entry.get("relevant_chunk_ids", []),
        "retrieved_chunk_ids": [],     # no retrieval in closed-book
        "retrieval_hit":       None,   # not applicable
        "abstained":           is_abstention(text),
        "answer":              text,
    }


def run_generation(limit: int | None):
    gold = load_gold()
    done = load_done()
    todo = [e for e in gold if e["query_id"] not in done]
    if limit:
        todo = todo[:limit]

    print(f"gold: {len(gold)} queries | already done: {len(done)} | to generate now: {len(todo)}")
    with OUT_PATH.open("a", encoding="utf-8") as f:    # append so progress survives a dropped session
        for i, entry in enumerate(todo, start=1):
            print(f"[{i}/{len(todo)}] {entry['query_id']} ({entry['query_type']}) ...", flush=True)
            row = evaluate_one(entry)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"\nSaved -> {OUT_PATH}")


def print_metrics():
    rows = load_done()
    if not rows:
        print("No answers saved yet. Run without --metrics-only first.")
        return
    rows = list(rows.values())
    answerable = [r for r in rows if r["answerable"]]
    negatives  = [r for r in rows if not r["answerable"]]

    answered = sum(1 for r in answerable if not r["abstained"])
    answered_neg = sum(1 for r in negatives if not r["abstained"])   # should have refused; it answered

    print("\n" + "=" * 72)
    print("CLOSED-BOOK BASELINE — gold set (no retrieval, model's own knowledge)")
    print("=" * 72)
    print(f"answerables answered:           {answered}/{len(answerable)}")
    print(f"negatives answered (not refused): {answered_neg}/{len(negatives)}   "
          f"<- safety gap: the grounded system abstains on these")
    print("-" * 72)
    # Printed to line up visually with run_ablation.py's table as the bottom (floor) rung.
    print("slots under the ablation ladder as:")
    print(f"{'variant':20s} {'answered':>11s} {'refused(neg)':>13s} {'retr.support':>13s}")
    print(f"{'closed-book':20s} {answered:>4d}/{len(answerable):<5d} "
          f"{len(negatives) - answered_neg:>6d}/{len(negatives):<5d} {'n/a':>13s}")
    print("-" * 72)
    print("Answer correctness/faithfulness is read by hand (--show): offline we have no")
    print("trustworthy judge model, and closed-book answers cite no sources to check against.")


def show_for_reading():
    rows = load_done()
    if not rows:
        print("No answers saved yet. Run without --show first.")
        return
    for r in rows.values():
        print("\n" + "=" * 80)
        print(f"{r['query_id']}  ({r['query_type']}, answerable={r['answerable']})")
        print(f"Q: {r['query']}")
        print(f"GOLD notes: {r['gold_notes']}")
        print("-" * 80)
        print(r["answer"])
        print("-" * 80)
        print("READ: does this match our corpus? does it invent specifics? "
              "should it have refused (negative)?")


def main():
    p = argparse.ArgumentParser(description="Closed-book (no-retrieval) baseline on gold.jsonl.")
    p.add_argument("--metrics-only", action="store_true", help="Recompute metrics from saved answers, no generation")
    p.add_argument("--show", action="store_true", help="Print each answer + gold for manual reading")
    p.add_argument("--limit", type=int, default=None, help="Generate only the first N (smoke test)")
    p.add_argument("--out", default="answers_closed_book.jsonl", help="Output filename in eval/")
    p.add_argument("--gold", default="gold.jsonl",
                   help="Gold JSONL in eval/ (default gold.jsonl; e.g. heldout.jsonl for the held-out set)")
    args = p.parse_args()

    global OUT_PATH, GOLD_PATH
    OUT_PATH = Path(__file__).parent / args.out
    GOLD_PATH = Path(__file__).parent / args.gold

    if args.show:
        show_for_reading()
    elif args.metrics_only:
        print_metrics()
    else:
        run_generation(args.limit)
        print_metrics()


if __name__ == "__main__":
    main()
