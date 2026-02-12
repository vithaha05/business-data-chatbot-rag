from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


def _save_temp_file(uploaded_file, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    file_path = data_dir / uploaded_file.name
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def _load_single_file(path: Path) -> List[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".csv":
        loader = CSVLoader(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loader.load()


def process_uploaded_files(uploaded_files, data_dir: Path) -> List[Document]:
    """Save uploaded files, load them with LangChain loaders, and chunk into Documents."""
    all_docs: List[Document] = []
    for uf in uploaded_files:
        saved_path = _save_temp_file(uf, data_dir)
        docs = _load_single_file(saved_path)
        # Add filename to metadata for later source citation
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata.setdefault("source", saved_path.name)
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
    )
    chunked_docs = splitter.split_documents(all_docs)
    return chunked_docs

