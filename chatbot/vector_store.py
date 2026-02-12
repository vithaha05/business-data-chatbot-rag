from pathlib import Path
from typing import List

from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma


def _get_embeddings():
    # Uses OpenAI embeddings by default; can be swapped for other providers if needed.
    return OpenAIEmbeddings()


def load_or_create_vector_store(
    documents: List[Document],
    embeddings_dir: Path,
    backend: str = "faiss",
):
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    if backend == "chroma":
        persist_directory = embeddings_dir / "chroma_db"
        vectordb = Chroma.from_documents(
            documents=documents,
            embedding=_get_embeddings(),
            persist_directory=str(persist_directory),
        )
        vectordb.persist()
        return vectordb

    # Default to FAISS
    faiss_path = embeddings_dir / "faiss_index"
    vectordb = FAISS.from_documents(documents, _get_embeddings())
    faiss_path.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(faiss_path))
    return vectordb

