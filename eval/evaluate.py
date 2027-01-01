"""Retrieval evaluation: python eval/evaluate.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag.app import MIN_SCORE, build_index, extractive_llm
from rag.core import NO_ANSWER, answer, retrieve

questions = json.loads((ROOT / "eval" / "questions.json").read_text())
known = [q for q in questions if q["source"]]
unknown = [q for q in questions if not q["source"]]

for size, overlap in [(200, 40), (500, 100)]:
    index, embed = build_index(ROOT / "docs", size, overlap)
    for min_score in (0.3, MIN_SCORE):
        hits, top1, misses = 0, 0, []
        for q in known:
            found = [h.source for h in retrieve(q["question"], index, embed, 3, min_score)]
            hits += q["source"] in found
            top1 += found[:1] == [q["source"]]
            if q["source"] not in found:
                misses.append(q["question"])
        refused = sum(
            answer(q["question"], index, embed, extractive_llm, 3, min_score).text == NO_ANSWER
            for q in unknown)
        print(f"size={size} overlap={overlap} min_score={min_score} chunks={len(index)} "
              f"hit@3={hits}/{len(known)} top1={top1}/{len(known)} "
              f"refused={refused}/{len(unknown)}")
        for m in misses:
            print("   missed:", m)
