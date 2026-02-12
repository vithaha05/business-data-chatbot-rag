## AI-Powered Business Data Chatbot

This project is a simple **RAG (Retrieval-Augmented Generation) chatbot** built with **LangChain**, **OpenAI**, **FAISS / Chroma**, and **Streamlit**.  
It lets you **upload business documents or datasets** (PDF / CSV / TXT) and then **ask natural-language questions** about them.

### Features

- **Document upload**: PDF, CSV, TXT
- **Automatic chunking & embeddings**
- **Vector store**: FAISS or Chroma
- **RAG-based QA** using LangChain
- **Conversation memory** (context-aware chat)
- **Source citation** (see which chunks were used)
- **Streamlit UI** with upload, chat window, and chat history

---

## 1. Project Structure

```text
business-chatbot/
├ app.py                  # Streamlit UI
├ data/                   # Uploaded raw files (created at runtime)
├ embeddings/             # Persisted vector stores (FAISS / Chroma)
├ chatbot/
│ ├ __init__.py
│ ├ ingest.py             # Load & chunk documents
│ ├ vector_store.py       # Create / persist vector DB
│ ├ qa_chain.py           # LangChain conversational RAG chain
├ requirements.txt
├ README.md
```

---

## 2. Installation & Running

### 2.1. Create virtual environment (recommended)

```bash
cd business-chatbot
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
```

### 2.2. Install dependencies

```bash
pip install -r requirements.txt
```

### 2.3. Set OpenAI API key

Either export it as an environment variable:

```bash
export OPENAI_API_KEY="sk-..."
```

Or enter it in the **sidebar field** in the Streamlit UI (it will also be written into `os.environ` for this session).

### 2.4. Run the app

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

---

## 3. How It Works (RAG Overview)

### 3.1. What is RAG?

**Retrieval-Augmented Generation (RAG)** is a pattern where:

- You **retrieve** relevant chunks of text from your own data using a vector database.
- You then pass those chunks, plus the user’s question, into an **LLM** (like GPT-4/`gpt-4o-mini`) to generate an answer.

This allows the model to **answer with up-to-date, domain-specific information**, without retraining the model.

---

## 4. How Embeddings Are Generated

- When you upload documents, they are first converted to plain text and split into **chunks**.
- Each chunk is passed through an **embedding model** (`OpenAIEmbeddings` in `vector_store.py`), which converts text into a high-dimensional **vector** (a list of numbers).
- Intuitively, chunks with **similar meaning** get vectors that are **close together** in this vector space.

Relevant code (conceptual):

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS, Chroma

embeddings = OpenAIEmbeddings()
vectordb = FAISS.from_documents(documents, embeddings)
```

These vectors are stored in either:

- **FAISS** index (local, in `embeddings/faiss_index/`)
- **ChromaDB** persistent store (in `embeddings/chroma_db/`)

---

## 5. How the Chatbot Retrieves Answers

### 5.1. Data ingestion (`chatbot/ingest.py`)

- Uploaded files are saved into `data/`.
- Depending on the extension, an appropriate loader is used:
  - PDF → `PyPDFLoader`
  - TXT → `TextLoader`
  - CSV → `CSVLoader`
- Documents are then **chunked** using `RecursiveCharacterTextSplitter` into ~1000-character overlapping chunks.
- Each chunk includes metadata (e.g., `source` filename) for later citation.

### 5.2. Vector store creation (`chatbot/vector_store.py`)

- Chunks are embedded with `OpenAIEmbeddings`.
- Vector DB is created:
  - **FAISS** (default), saved in `embeddings/faiss_index/`
  - or **Chroma** (if selected), persisted in `embeddings/chroma_db/`

### 5.3. Retrieval + LLM (`chatbot/qa_chain.py`)

- A `ChatOpenAI` model is wrapped in a **ConversationalRetrievalChain**:
  - Uses the vector store’s retriever (`as_retriever`) to fetch top-k similar chunks for each question.
  - Has **conversation memory** (`ConversationBufferMemory`) so the model sees the past chat.
  - Returns both:
    - The **answer text**
    - The **source documents** (`source_documents`) used in the answer

Conceptual snippet:

```python
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

llm = ChatOpenAI(temperature=0.1, model="gpt-4o-mini")
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer",
)

retriever = vectordb.as_retriever(search_kwargs={"k": 4})
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True,
)
```

When you ask something like **"What is total revenue?"**:

1. Your question is embedded into a vector.
2. The vector DB performs **similarity search** to find the most relevant chunks.
3. Those chunks + your question + conversation history are sent to the LLM.
4. The LLM generates a natural-language answer grounded in the retrieved context.
5. The UI also shows the **source chunks** so you can see where the answer came from.

---

## 6. Example Queries

Once your data is uploaded and processed, try:

- **"What is total revenue?"**
- **"Which product sold most?"**
- **"Summarize this document."**
- **"How did revenue change over time?"**
- **"What are the main insights from these reports?"**

---

## 7. Notes & Extensions

- You can swap out `OpenAIEmbeddings` and `ChatOpenAI` for other providers (e.g. local models) with minimal code changes.
- You can adjust:
  - **Chunk size / overlap** in `ingest.py`
  - **Top-k retrieved documents** in `qa_chain.py`
- For production, consider:
  - Authentication around the Streamlit app
  - Persistent, named user sessions
  - More robust storage (cloud object store, managed vector DB, etc.)

