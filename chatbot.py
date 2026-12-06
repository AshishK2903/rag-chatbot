import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional

import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from state import ChatState

load_dotenv()

# ----------------------------- Config -----------------------------
INDEX_DIR = Path(os.getenv("INDEX_DIR", "faiss_indexes"))
MAX_PDF_MB = 25
MAX_HISTORY_MESSAGES = 40  # messages kept in the prompt (full history stays in SQLite)

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# ------------------- Per-thread vector stores -------------------
# FAISS indexes are saved to disk (INDEX_DIR/<thread_id>/) and lazily reloaded,
# so they survive restarts just like the SQLite chat history does.
_lock = threading.RLock()
_STORES: Dict[str, FAISS] = {}
_METADATA: Dict[str, dict] = {}


def _safe_id(thread_id) -> str:
    """Make a thread id safe to use as a directory name."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id))


def _get_store(thread_id: Optional[str]) -> Optional[FAISS]:
    if not thread_id:
        return None
    key = _safe_id(thread_id)
    with _lock:
        if key in _STORES:
            return _STORES[key]
        path = INDEX_DIR / key
        if (path / "index.faiss").exists():
            # Safe: we wrote this index ourselves; never load indexes from untrusted sources.
            store = FAISS.load_local(
                str(path), embeddings, allow_dangerous_deserialization=True
            )
            _STORES[key] = store
            return store
    return None


def _get_metadata(thread_id: Optional[str]) -> dict:
    if not thread_id:
        return {}
    key = _safe_id(thread_id)
    with _lock:
        if key in _METADATA:
            return _METADATA[key]
        meta_file = INDEX_DIR / key / "meta.json"
        if meta_file.exists():
            _METADATA[key] = json.loads(meta_file.read_text())
            return _METADATA[key]
    return {}


def file_already_indexed(thread_id: str, file_bytes: bytes) -> bool:
    """True if this exact file (by content hash) is already indexed for the thread."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    meta = _get_metadata(thread_id)
    return any(f["hash"] == file_hash for f in meta.get("files", []))


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Add a PDF to the thread's FAISS index (creating it if needed) and persist it.
    Raises ValueError with a user-friendly message on bad input.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")
    if len(file_bytes) > MAX_PDF_MB * 1024 * 1024:
        raise ValueError(f"PDF is larger than {MAX_PDF_MB} MB.")

    name = filename or "uploaded.pdf"
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    existing = _get_metadata(thread_id)
    if any(f["hash"] == file_hash for f in existing.get("files", [])):
        return existing  # identical file already indexed

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        docs = PyPDFLoader(temp_path).load()

        # Replace the temp path with the real filename; make page numbers 1-based.
        for d in docs:
            d.metadata["source"] = name
            d.metadata["page_number"] = int(d.metadata.get("page", 0)) + 1

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
        if not chunks:
            raise ValueError(
                "No extractable text found. This looks like a scanned or image-only PDF; "
                "run OCR on it first."
            )

        with _lock:
            store = _get_store(thread_id)
            if store is None:
                store = FAISS.from_documents(chunks, embeddings)
            else:
                store.add_documents(chunks)

            key = _safe_id(thread_id)
            path = INDEX_DIR / key
            path.mkdir(parents=True, exist_ok=True)
            store.save_local(str(path))

            files = list(existing.get("files", []))
            files.append(
                {"filename": name, "hash": file_hash, "pages": len(docs), "chunks": len(chunks)}
            )
            meta = {
                "filename": name,  # most recently added file
                "files": files,
                "documents": sum(f["pages"] for f in files),
                "chunks": sum(f["chunks"] for f in files),
            }
            (path / "meta.json").write_text(json.dumps(meta))
            _STORES[key] = store
            _METADATA[key] = meta
            return meta
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


# ----------------------------- Tools -----------------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_weather_data(city: str) -> dict:
    """
    Fetch the current weather for a given city (e.g. 'London', 'Tokyo').
    Returns temperature, humidity and a short description of the conditions.
    """
    api_key = os.getenv("OPENWEATHERMAP_API_KEY")
    if not api_key:
        return {"error": "OPENWEATHERMAP_API_KEY is not set in the .env file"}

    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        if r.status_code == 404:
            return {"error": f"City '{city}' not found"}
        if r.status_code == 401:
            return {"error": "Invalid or not-yet-activated OpenWeatherMap API key"}
        r.raise_for_status()

        data = r.json()
        return {
            "city": data["name"],
            "country": data["sys"]["country"],
            "temperature_c": data["main"]["temp"],
            "humidity_percent": data["main"]["humidity"],
            "description": data["weather"][0]["description"],
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Search the PDF(s) uploaded to this chat and return the most relevant passages
    with their source file and page number.
    """
    # thread_id comes from the run config, never from the model.
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    store = _get_store(thread_id)
    if store is None:
        return {"error": "No document indexed for this chat. Upload a PDF first.", "query": query}

    retriever = store.as_retriever(
        search_type="mmr", search_kwargs={"k": 4, "fetch_k": 20}
    )
    results = retriever.invoke(query)
    return {
        "query": query,
        "passages": [
            {
                "text": d.page_content,
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page_number"),
            }
            for d in results
        ],
    }


tools = [search_tool, calculator, get_weather_data, rag_tool]
llm_with_tools = llm.bind_tools(tools)


# ----------------------------- Graph -----------------------------
def _system_prompt(thread_id: Optional[str]) -> SystemMessage:
    meta = _get_metadata(thread_id)
    if meta:
        files = ", ".join(f["filename"] for f in meta.get("files", []))
        doc_part = (
            f"The user has uploaded these PDFs to this chat: {files}. "
            "For any question about their content, call `rag_tool`. Answer ONLY from the "
            "retrieved passages and cite the page, e.g. (report.pdf, p. 3). If the passages "
            "do not contain the answer, say it was not found in the document instead of guessing."
        )
    else:
        doc_part = (
            "No PDF has been uploaded to this chat. Do not call `rag_tool`; if the user asks "
            "about a document, ask them to upload a PDF first."
        )
    return SystemMessage(
        content=(
            "You are a helpful assistant. "
            f"{doc_part} "
            "You can also use web search, weather and calculator tools when helpful."
        )
    )


def chat_node(state: ChatState, config: RunnableConfig):
    """LLM node that may answer or request a tool call."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")

    history = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=len,  # count messages, not tokens
        max_tokens=MAX_HISTORY_MESSAGES,
        start_on="human",
        include_system=False,
    )
    response = llm_with_tools.invoke([_system_prompt(thread_id), *history], config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# Persistent (SQLite) checkpointer
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# ------------------------ Utility functions ------------------------
def retrieve_all_threads() -> list:
    """Thread ids ordered oldest -> newest (checkpointer.list yields newest first)."""
    newest_first = dict.fromkeys(
        cp.config["configurable"]["thread_id"] for cp in checkpointer.list(None)
    )
    return list(reversed(list(newest_first)))


def thread_has_document(thread_id: str) -> bool:
    return bool(_get_metadata(thread_id))


def thread_document_metadata(thread_id: str) -> dict:
    return _get_metadata(thread_id)
