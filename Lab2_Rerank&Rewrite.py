import pandas as pd

from rag_core import get_vectorstore, retrieve
from test_questions import TESTS

def rank_of(docs, sec_id):
    for i, d in enumerate(docs, 1):
        if d.metadata["section_id"] == sec_id:
            return i
    return None

def evaluate(vs, rerank):
    rows = []
    for q, sec_id, _ in TESTS:
        docs = retrieve(vs, q, k=10, rerank=rerank, fetch_k=10)
        r = rank_of(docs, sec_id)
        rows.append({
            "question":q[:45], 
            "section_id": sec_id, 
            "rank": r, 
            "top1": docs[0].metadata["section_id"], 
            "hit@1": r==1, 
            "hit@3": r is not None and r<=3, 
            "rr": 1/r if r else 0.0
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    vs = get_vectorstore()
    base, rr = evaluate(vs, rerank=False), evaluate(vs, rerank=True)

    summary = pd.DataFrame({
        "baseline": [base["hit@1"].mean(),
                     base["hit@3"].mean(), 
                     base["rr"].mean()],
        "re-ranked": [rr["hit@1"].mean(), rr["hit@3"].mean(), rr["rr"].mean()]
    }, index=["Hit@1", "Hit@3", "MRR@10"])

    summary["change"] = (summary["re-ranked"] - summary["baseline"]).round(3)
    print(summary.to_string())

    both = base[["question", "section_id", "rank"]].rename(columns={"rank":"rank_before"})
    both["rank_after"] = rr["rank"]
    changed = both[both.rank_before != both.rank_after]
    print(f"\nLength: {len(changed)} question changed ranks")
    if len(changed):
        print(changed.to_string(index=False))
    both.to_csv("rerank_results.csv", index = False)