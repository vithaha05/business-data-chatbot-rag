import os
from pathlib import Path
from typing import Optional

import streamlit as st

from chatbot.ingest import process_uploaded_files
from chatbot.vector_store import load_or_create_vector_store
from chatbot.qa_chain import build_qa_chain


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMB_DIR = BASE_DIR / "embeddings"


def get_api_key() -> Optional[str]:
    # Prefer env var, allow user override in UI
    return os.getenv("OPENAI_API_KEY")


def main() -> None:
    st.set_page_config(page_title="Business Data Chatbot", layout="wide")
    st.title("💼 AI-Powered Business Data Chatbot")

    with st.sidebar:
        st.header("Configuration")
        default_key = get_api_key() or ""
        api_key = st.text_input(
            "OpenAI API Key",
            value=default_key,
            type="password",
            help="Leave blank to rely on OPENAI_API_KEY environment variable.",
        )

        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        db_backend = st.selectbox("Vector Store Backend", ["FAISS", "Chroma"], index=0)

    st.subheader("Upload Business Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, CSV, or TXT files",
        type=["pdf", "csv", "txt"],
        accept_multiple_files=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None

    if uploaded_files and st.button("Process Documents"):
        with st.spinner("Processing documents and building knowledge base..."):
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            EMB_DIR.mkdir(parents=True, exist_ok=True)

            docs = process_uploaded_files(uploaded_files, DATA_DIR)
            vectordb = load_or_create_vector_store(
                docs, EMB_DIR, backend=db_backend.lower()
            )
            qa_chain = build_qa_chain(vectordb)
            st.session_state.qa_chain = qa_chain
            st.session_state.chat_history = []
        st.success("Documents processed successfully! You can start chatting below.")

    st.subheader("Chat")
    user_question = st.text_input(
        "Ask a question about your business data:",
        placeholder="e.g. What is total revenue?",
    )

    if st.session_state.qa_chain is None:
        st.info("Upload and process documents first to start chatting.")
    else:
        if user_question:
            with st.spinner("Thinking..."):
                res = st.session_state.qa_chain(
                    {"question": user_question, "chat_history": st.session_state.chat_history}
                )
                answer = res.get("answer") or res.get("result") or ""
                source_docs = res.get("source_documents", [])

                st.session_state.chat_history.append(("user", user_question))
                st.session_state.chat_history.append(("assistant", answer))

            st.markdown("**Answer:**")
            st.write(answer)

            if source_docs:
                with st.expander("Show sources"):
                    for i, d in enumerate(source_docs, start=1):
                        st.markdown(f"**Source {i}:**")
                        st.write(d.page_content[:1000])
                        meta = d.metadata or {}
                        if meta:
                            st.caption(str(meta))

    st.subheader("Chat History")
    for role, content in st.session_state.chat_history:
        if role == "user":
            st.markdown(f"**You:** {content}")
        else:
            st.markdown(f"**Bot:** {content}")


if __name__ == "__main__":
    main()

