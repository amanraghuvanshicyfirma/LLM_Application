from guardrails import safe_answer
from rag_core import get_llm, get_vectorstore

if __name__ == "__main__":
    vs, llm, history = get_vectorstore(), get_llm(), []
    print(f"Safe Version: KAVERI STORE ASSISTANT (/quit to exit)")
    while True:
        try:
            q = input("\nYou: ").strip()
        except EOFError:
            break

        if q == "/quit":
            break

        if not q:
            continue

        text, issues, _ = safe_answer(vs, llm, q, history)

        print(f"Bot: {text}")

        if issues:
            print(f"[Guardrails: ]", "; ".join(issues))

        history += [("user", q), ("assistant", text)]