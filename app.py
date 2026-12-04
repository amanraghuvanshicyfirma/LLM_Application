import os
import streamlit as st

try:
    for key in ("LLM_API_KEY","LLM_MODEL", "LLM_BASE_URL"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass

from rag_core import answer, get_llm, get_vectorstore

st.set_page_config(page_title = "Kaveri Policy Assitant", page_icon = "🏠")
st.title("Kaveri Policy Assistant")
st.caption("Answers come only from the Kaveri Home Stores Customer Policy Handbook V3.2.")

@st.cache_resource
def load():
    return get_vectorstore(), get_llm()

vs, llm = load()

with st.sidebar:
    st.header("Settings")
    k = st.slider("Passages to retrieve (k)", 2, 8, 4)
    reranker = st.toggle("Use Re Ranking", value = False)
    if st.button("Clear Chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])


if question := st.chat_input("Ask about delivery, refunds, returns, warranty, products......"):
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role":"user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the handbook..."):
            a = answer(vs, llm, question, history, k=k, rerank=reranker)
        st.markdown(a.text)

        if a.cited:
            with st.expander(f"Sources ({len(a.cited)})"):
                for n in a.cited:
                    d = a.sources[n-1]
                    st.markdown(f"**[{n}]: {d.metadata["section"]} | (page: {d.metadata["page"]})")
                    st.caption(d.page_content[:600])
    st.session_state.messages.append({
        "role": "assistant", 
        "content": a.text
    })