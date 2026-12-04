# python Lab1_CLI
# python Lab1_CLI --rebuild

import sys

from rag_core import answer, get_llm, get_vectorstore, load_chunks

if __name__ == "__main__":
    chunks = load_chunks()
    print(f"Loaded: {len(chunks)} | Sample: {chunks[3].metadata}")

    # Setup vectorstore
    vs = get_vectorstore(rebuild="--rebuild" in sys.argv)
    # LLM
    llm = get_llm()

    # History
    history = []

    print(f"Kaveri Policy Assistant. Ask a question (or /quit to leave the application)")

    while True:
        try:
            q = input("\nYou: ").strip()
        except EOFError:
            break

        if q in ("/quit", "/exit"):
            break

        if not q:
            continue

        a = answer(vs, llm, q, history)

        if a.standalone != q:
            print(f"[SEARCHED FOR :{a.standalone}]")

        print(f"\nBOT: {a.text}")

        for n in a.cited:
            d = a.sources[n-1]
            print(f"[{n}]: {d.metadata["section"]} -> [PAGE CONTENT: {d.metadata["page"]}]")

        history += [("user", q), ("assistant", a.text)]