"""
run_ablation.py — ablation ladder on the gold set (the fair, apples-to-apples numeric result).

Runs eval/gold.jsonl through the real answer pipeline under a sequence of retrieval
configurations, each writing to its own answers file, then prints one comparison table of
answered / correctly-refused / retrieval-support. Every variant uses the SAME prompt and the
SAME model and differs ONLY in retrieval, so the table isolates what each retrieval component
contributes. That is why it is a fair comparison: unlike quoting another paper's benchmark
number, every row here runs on the identical questions and corpus.

The ladder:
    dense              dense retrieval only (MedCPT), no keyword, no reranker
    hybrid             dense + BM25 hybrid, no reranker            <- plain-RAG baseline
    hybrid+rerank      + cross-encoder reranker (safety net off)   <- already have (95/100)
    hybrid+rerank+net  + retrieval safety net  (full system)       <- already have (98/100)

Two of the four rungs are already generated, so by default this only needs to generate the
two missing ones (dense, hybrid). The full system and the no-net rung reuse their existing
answer files, so no GPU time is spent regenerating them.

This is the GENERATION side (it needs the GPU box + llama-cpp, via src.answer, run in a child
process). The retrieval-only recall@k numbers come from eval/eval_retrieval.py (dense, hybrid)
and eval/compare_rerankers.py (+reranker) and need no generation — see RUN_CHECKLIST.txt.

How config is handled: for each variant it patches config.yaml (retrieval.mode,
reranker.enabled, reranker.safety_net.enabled), runs `python -m eval.eval_answers` in a fresh
process so the patched config is read cleanly, then ALWAYS restores config.yaml from a
byte-exact backup. Your comments and formatting in config.yaml are never changed. If the
process is force-killed mid-run, restore with:  git checkout config.yaml

Usage (on the box, from the project root):
    python -m eval.run_ablation                 # generate the missing rungs, then print the table
    python -m eval.run_ablation --only dense    # run just one variant
    python -m eval.run_ablation --table-only     # just print the table from saved files, no runs
    python -m eval.run_ablation --limit 5        # smoke test: first 5 gold queries per variant
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent
CONFIG = _ROOT / "config.yaml"
EVAL_DIR = Path(__file__).resolve().parent
GOLD = EVAL_DIR / "gold.jsonl"

# Kept in sync with src/answer.py NO_EVIDENCE. Duplicated on purpose so this orchestrator
# stays dependency-light (no torch/faiss import), the same reason verify_answer.py duplicates it.
NO_EVIDENCE = "The provided sources do not contain enough information to answer this question."

# Each variant: the config values that define it, plus the answers file it reads/writes.
# The last two point at the files already generated in earlier sessions, so they are reused
# rather than regenerated (identical config -> identical deterministic answers).
VARIANTS = {
    "dense":             {"mode": "dense",  "rerank": False, "net": False,
                          "file": "answers_ablation_dense.jsonl"},
    "hybrid":            {"mode": "hybrid", "rerank": False, "net": False,
                          "file": "answers_ablation_hybrid.jsonl"},
    "hybrid+rerank":     {"mode": "hybrid", "rerank": True,  "net": False,
                          "file": "answers_gold_47docs.jsonl"},
    "hybrid+rerank+net": {"mode": "hybrid", "rerank": True,  "net": True,
                          "file": "answers_gold_47docs_safetynet.jsonl"},
}


def _gold_ids() -> set[str]:
    return {json.loads(l)["query_id"] for l in GOLD.read_text().splitlines() if l.strip()}


def _is_complete(path: Path, gold_ids: set[str]) -> bool:
    """True if `path` already has an answer for every gold query (so no run is needed)."""
    if not path.exists():
        return False
    have = {json.loads(l)["query_id"] for l in path.read_text().splitlines() if l.strip()}
    return gold_ids.issubset(have)


def _apply_variant(cfg: dict, v: dict) -> None:
    cfg["retrieval"]["mode"] = v["mode"]
    cfg.setdefault("reranker", {})["enabled"] = v["rerank"]
    cfg["reranker"].setdefault("safety_net", {})["enabled"] = v["net"]


def run_variant(name: str, limit: int | None, gold_ids: set[str]) -> None:
    v = VARIANTS[name]
    out = EVAL_DIR / v["file"]

    if limit is None and _is_complete(out, gold_ids):
        print(f"=== variant: {name}  -> already complete ({out.name}), skipping ===", flush=True)
        return

    backup = CONFIG.with_suffix(".yaml.ablation_bak")
    shutil.copyfile(CONFIG, backup)                 # byte-exact backup; comments preserved on restore
    try:
        cfg = yaml.safe_load(CONFIG.read_text())
        _apply_variant(cfg, v)
        CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))

        cmd = [sys.executable, "-m", "eval.eval_answers", "--out", v["file"]]
        if limit:
            cmd += ["--limit", str(limit)]
        print(f"\n=== variant: {name}  (mode={v['mode']}, rerank={v['rerank']}, net={v['net']}) ===",
              flush=True)
        subprocess.run(cmd, cwd=str(_ROOT), check=True)
    finally:
        shutil.copyfile(backup, CONFIG)             # ALWAYS restore the original bytes
        backup.unlink(missing_ok=True)


def _metrics(path: Path):
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    ans = [r for r in rows if r.get("answerable")]
    neg = [r for r in rows if not r.get("answerable")]
    return {
        "answered": sum(1 for r in ans if not r.get("abstained")), "n_ans": len(ans),
        "refused":  sum(1 for r in neg if r.get("abstained")),     "n_neg": len(neg),
        "hit":      sum(1 for r in ans if r.get("retrieval_hit")),
    }


def print_table() -> None:
    print("\n" + "=" * 72)
    print("ABLATION LADDER — gold set (same prompt, same model; retrieval differs)")
    print("=" * 72)
    print(f"{'variant':20s} {'answered':>11s} {'refused(neg)':>13s} {'retr.support':>13s}")
    print("-" * 72)
    for name, v in VARIANTS.items():
        m = _metrics(EVAL_DIR / v["file"])
        if m is None:
            print(f"{name:20s} {'(not run)':>11s}")
            continue
        print(f"{name:20s} {m['answered']:>4d}/{m['n_ans']:<5d} "
              f"{m['refused']:>6d}/{m['n_neg']:<5d} {m['hit']:>6d}/{m['n_ans']:<5d}")
    print("-" * 72)
    print("retrieval recall@k (no generation needed) — run separately:")
    print("    python -m eval.eval_retrieval --mode dense")
    print("    python -m eval.eval_retrieval --mode hybrid")
    print("    python -m eval.compare_rerankers        # hybrid + cross-encoder")
    print("\nfaithfulness per variant — run (per answers file):")
    for name, v in VARIANTS.items():
        tag = name.replace("+", "_")
        print(f"    python -m src.verify_answer --answers eval/{v['file']} "
              f"--chunks data/chunks/chunks.jsonl --verify "
              f"--verdicts-out eval/verdicts_ablation_{tag}.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description="Ablation ladder on the gold set.")
    p.add_argument("--only", choices=list(VARIANTS), help="Run just one variant")
    p.add_argument("--table-only", action="store_true", help="Print the table from saved files, no runs")
    p.add_argument("--limit", type=int, default=None, help="First N gold queries per variant (smoke test)")
    args = p.parse_args()

    if args.table_only:
        print_table()
        return

    gold_ids = _gold_ids()
    for name in ([args.only] if args.only else list(VARIANTS)):
        run_variant(name, args.limit, gold_ids)
    print_table()


if __name__ == "__main__":
    main()
