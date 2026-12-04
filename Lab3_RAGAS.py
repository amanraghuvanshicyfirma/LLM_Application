import asyncio
import os

import pandas as pd
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

from rag_core import answer, get_llm, get_vectorstore
from test_questions import TESTS

K = int(os.getenv("RAG_K", "4")) # The number of relevant document to be retrieved using RAG
RERANK = os.getenv("RAG_RERANK", "false").lower() == "true"

# Recall asks: Did we retrieve the necessary information?
# Precision asks: How much of what we retrieved was relevant?
# Faithfulness asks: Did the LLM generate an answer supported by the retrieved information?

async def main():
    vs, llm = get_vectorstore(), get_llm()
    rows = []

    async with AsyncOpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL") or None,
    ) as client:
        judge = llm_factory(
            os.getenv("JUDGE_MODEL") or os.environ["LLM_MODEL"],
            provider="openai",
            client=client,
        )
        faithfulness_score = Faithfulness(llm=judge)
        recall = ContextRecall(llm=judge)
        precision = ContextPrecision(llm=judge)

        for question, _section_id, reference in TESTS:
            a = answer(vs, llm, question, k=K, rerank=RERANK)
            contexts = [d.page_content for d in a.sources]
            faithfulness = await faithfulness_score.ascore(
                user_input=question, response=a.text, retrieved_contexts=contexts
            )
            recall_score = await recall.ascore(
                user_input=question, reference=reference, retrieved_contexts=contexts
            )
            precision_score = await precision.ascore(
                user_input=question, reference=reference, retrieved_contexts=contexts
            )
            rows.append({
                "question": question[:45],
                "Faithfulness_score": faithfulness.value,
                "Recall_Score": recall_score.value,
                "Precision_Score": precision_score.value,
                "answer": a.text[:120],
            })
            print(f"Scored: {question[:50]}")

    df = pd.DataFrame(rows)
    df.to_csv(f"RAGAS_K_{K}_{'rerank' if RERANK else 'base'}.csv", index=False)

    means = df[["Faithfulness_score", "Recall_Score", "Precision_Score"]].mean().round(3)
    print("\nAverage scores (0 to 1):\n" + means.to_string())
    weakest = means.idxmin()
    advice = {
        "Faithfulness_score": "Generation: tighten the SYSTEM prompt, require citations per sentence, or try a stronger model.",
        "Recall_Score": "Retrieval is missing needed passages: raise k, improve chunking, or add hybrid search or query rewriting.",
        "Precision_Score": "Irrelevant passages are ranked high: turn on the re-ranker or lower k.",
    }
    print(f"\nWeakest metric: {weakest} -> {advice[weakest]}")
    print("\nLowest-scoring questions:")
    print(df.sort_values(weakest).head(3)[["question", weakest]].to_string(index=False))


if __name__ == "__main__":
    asyncio.run(main())