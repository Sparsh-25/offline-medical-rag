"""
compare_systems.py — Route A + Route B side-by-side, graded by OUR deterministic checker.

Prints one table comparing every answer file we have, on the IDENTICAL gold questions, with two
kinds of column:

  behaviour (from the rows directly):
    answered     — answerable queries that were answered (not abstained)
    refused(neg) — negatives (answerable=False) correctly refused

  faithfulness (from src.verify_answer, run here — no model, fully deterministic):
    supported / miscited / ratio_mislabel / unsupported / not_a_claim  — per-claim verdict counts

This is the fair comparison: every system answered the same questions, and every answer is graded by
the same model-free checker against the same chunks. It reuses src.verify_answer's own functions
(decompose_claims, verify_claim, ...), so the grading here is identical to the project's Stage-9 check
— nothing is re-implemented. Torch-free: runs on a plain machine (no GPU).

Systems (any that are missing on disk are skipped, so this works at any stage):
    closed-book    eval/answers_closed_book.jsonl          no retrieval (floor; see note)
    self-rag-7b    eval/answers_selfrag.jsonl              Route B paper original (Llama-2-7B)
    ours (rerank)  eval/answers_gold_47docs.jsonl          Qwen3-32B, hybrid+reranker
    ours (full)    eval/answers_gold_47docs_safetynet.jsonl Qwen3-32B, +safety net (our full system)

Important reading notes (print with the table so they are not forgotten):
  - MODEL CONFOUND: self-rag is a 7B base; ours is Qwen3-32B. Self-RAG's reflection is trained into
    its checkpoint and cannot be run on our LLM, so this gap is inherent. Read it as "method+model",
    not a pure method comparison, and state it as a caveat.
  - GRADING IS LENIENT TOWARD SELF-RAG: it emits no [SOURCE n] citations, so each of its claims is
    checked against ALL provided passages (verify_answer's uncited fallback), not a single cited one.
    If ours is still more faithful under that leniency, the result is robust.
  - CLOSED-BOOK has no sources by design, so its faithfulness verdicts are trivially 'unsupported' —
    do not over-read them; closed-book's real signal is how many negatives it answered.

Usage (from the project root; needs the chunks file restored):
    python -m eval.compare_systems
    python -m eval.compare_systems --chunks data/chunks/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.verify_answer import (
    decompose_claims, resolve_evidence, verify_claim, load_chunk_texts, _seen_ids, NO_EVIDENCE,
)

EVAL_DIR = Path(__file__).resolve().parent
_ROOT = EVAL_DIR.parent

SYSTEMS = [
    ("closed-book",   "answers_closed_book.jsonl"),
    ("self-rag-7b",   "answers_selfrag.jsonl"),
    ("ours (rerank)", "answers_gold_47docs.jsonl"),
    ("ours (full)",   "answers_gold_47docs_safetynet.jsonl"),
]
VERDICTS = ("supported", "miscited", "ratio_mislabel", "unsupported", "not_a_claim")


def grade_file(path: Path, chunk_texts: dict[str, str]) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans = [r for r in rows if r.get("answerable")]
    neg = [r for r in rows if not r.get("answerable")]
    m = {
        "answered": sum(1 for r in ans if not r.get("abstained")), "n_ans": len(ans),
        "refused":  sum(1 for r in neg if r.get("abstained")),     "n_neg": len(neg),
        "claims":   0,
    }
    for v in VERDICTS:
        m[v] = 0
    for row in rows:
        if row.get("abstained") or row["answer"].strip() == NO_EVIDENCE:
            continue
        seen = _seen_ids(row)
        full_ev = resolve_evidence([], seen, chunk_texts)
        for claim in decompose_claims(row["answer"]):
            m["claims"] += 1
            cited_ev = resolve_evidence(claim["cited_sources"], seen, chunk_texts)
            m[verify_claim(claim, cited_ev, full_ev)["verdict"]] += 1
    return m


def main():
    p = argparse.ArgumentParser(description="Side-by-side system comparison graded by verify_answer.")
    p.add_argument("--chunks", default=str(_ROOT / "data" / "chunks" / "chunks.jsonl"))
    p.add_argument("--systems", nargs="*", default=None,
                   help="Custom label=filename pairs in eval/ (e.g. ours=answers_heldout.jsonl "
                        "self-rag=answers_heldout_selfrag.jsonl). Default = the standard gold-set systems.")
    args = p.parse_args()

    sysdefs = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in args.systems] if args.systems else SYSTEMS
    chunk_texts = load_chunk_texts(Path(args.chunks))
    present = [(label, EVAL_DIR / fn) for label, fn in sysdefs if (EVAL_DIR / fn).exists()]
    if not present:
        print("No answer files found yet in eval/. Run the ablation / closed-book / self-rag first.")
        return

    results = [(label, grade_file(path, chunk_texts)) for label, path in present]

    print("\n" + "=" * 92)
    print("SYSTEM COMPARISON — same gold questions, graded by our deterministic checker")
    print("=" * 92)
    hdr = f"{'system':14s} {'answered':>9s} {'refused':>8s} | {'claims':>6s} {'suppt':>6s} {'miscite':>7s} {'ratio':>6s} {'UNSUP':>6s} {'n/a':>5s}"
    print(hdr)
    print("-" * 92)
    for label, m in results:
        print(f"{label:14s} {m['answered']:>3d}/{m['n_ans']:<4d} {m['refused']:>3d}/{m['n_neg']:<3d} | "
              f"{m['claims']:>6d} {m['supported']:>6d} {m['miscited']:>7d} {m['ratio_mislabel']:>6d} "
              f"{m['unsupported']:>6d} {m['not_a_claim']:>5d}")
    print("-" * 92)
    print("suppt=supported  miscite=miscited  ratio=ratio_mislabel  UNSUP=unsupported(possible fabrication)  n/a=not_a_claim")
    print("\nNOTES (keep with the table):")
    print("  * MODEL CONFOUND: self-rag-7b is Llama-2-7B; ours is Qwen3-32B. Self-RAG's method is")
    print("    trained into its checkpoint and can't run on our LLM. Report as method+model, with")
    print("    the size gap stated as a caveat.")
    print("  * Grading is LENIENT toward self-rag (no citations -> checked vs ALL passages).")
    print("  * closed-book has no sources by design -> its 'unsupported' count is trivial; read its")
    print("    refused(neg) column instead.")


if __name__ == "__main__":
    main()
