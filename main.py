import uuid

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from chatbot import (
    MAX_PDF_MB,
    chatbot,
    file_already_indexed,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
)

st.set_page_config(page_title="LangGraph Chatbot", page_icon="💬")


# --------------------- Utility Functions ---------------------
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def to_history(messages) -> list:
    """Keep only user messages and assistant replies; skip tool calls/results."""
    history = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage) and msg.content:
            role = "assistant"
        else:
            continue
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        history.append({"role": role, "content": content})
    return history


def reset_chat():
    # Don't pile up empty chats if the current one is already empty.
    if st.session_state["message_history"]:
        thread_id = generate_thread_id()
        st.session_state["thread_id"] = thread_id
        add_thread(thread_id)
        st.session_state["message_history"] = []


def switch_thread(thread_id: str):
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = to_history(load_conversation(thread_id))


def thread_title(thread_id: str) -> str:
    """First user message as the title; cached once found."""
    titles = st.session_state["thread_titles"]
    if thread_id not in titles:
        for msg in load_conversation(thread_id):
            if isinstance(msg, HumanMessage):
                text = str(msg.content).strip().replace("\n", " ")
                titles[thread_id] = text[:40] + ("…" if len(text) > 40 else "")
                break
        else:
            return "New chat"  # not cached, so it updates after the first message
    return titles[thread_id]


# --------------------- Session Setup ---------------------
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    # oldest -> newest
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

add_thread(st.session_state["thread_id"])
thread_key = str(st.session_state["thread_id"])

# --------------------- Sidebar ---------------------
st.sidebar.title("RAG Chatbot")
st.sidebar.markdown("RAG Chatbot built with LangGraph and Streamlit.")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

# The widget key includes the thread id, so a file chosen in one chat
# is never silently re-indexed into another.
uploaded_pdf = st.sidebar.file_uploader(
    f"Upload a PDF for this chat (max {MAX_PDF_MB} MB)",
    type=["pdf"],
    key=f"pdf-{thread_key}",
)
if uploaded_pdf:
    pdf_bytes = uploaded_pdf.getvalue()
    if file_already_indexed(thread_key, pdf_bytes):
        st.sidebar.info(f"`{uploaded_pdf.name}` is already indexed for this chat.")
    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            try:
                ingest_pdf(pdf_bytes, thread_id=thread_key, filename=uploaded_pdf.name)
                status_box.update(label="✅ PDF indexed", state="complete", expanded=False)
            except ValueError as e:
                status_box.update(label=f"❌ {e}", state="error", expanded=True)
            except Exception as e:
                st.write(f"{type(e).__name__}: {e}")
                status_box.update(label="❌ Indexing failed", state="error", expanded=True)

# Backend metadata is the source of truth (survives refreshes and thread switches).
doc_meta = thread_document_metadata(thread_key)
if doc_meta:
    names = ", ".join(f"`{f['filename']}`" for f in doc_meta.get("files", []))
    st.sidebar.success(
        f"Using {names} ({doc_meta.get('chunks')} chunks from "
        f"{doc_meta.get('documents')} pages)"
    )
else:
    st.sidebar.info("No PDF indexed yet.")

st.sidebar.subheader("My conversations")
for tid in reversed(st.session_state["chat_threads"]):  # newest first
    label = ("▶ " if tid == thread_key else "") + thread_title(tid)
    if st.sidebar.button(label, key=f"side-thread-{tid}", use_container_width=True):
        if tid != thread_key:
            switch_thread(tid)
            st.rerun()

# --------------------- Main UI ---------------------
st.header("💬 RAG Chatbot")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None, "tool": None}

        def show_tool(name: str):
            """Create or update one status box for tool activity."""
            if name == status_holder["tool"]:
                return
            status_holder["tool"] = name
            label = f"🔧 Using `{name}` …"
            if status_holder["box"] is None:
                status_holder["box"] = st.status(label, expanded=True)
            else:
                status_holder["box"].update(label=label, state="running", expanded=True)

        def ai_only_stream():
            after_tool = False
            wrote_text = False
            for chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(chunk, ToolMessage):
                    after_tool = True
                    continue
                if not isinstance(chunk, AIMessageChunk):
                    continue

                # Tool name arrives in the first tool-call chunk, i.e. before the tool runs.
                for tc in chunk.tool_call_chunks or []:
                    if tc.get("name"):
                        show_tool(tc["name"])

                if isinstance(chunk.content, str) and chunk.content:
                    if after_tool and wrote_text:
                        yield "\n\n"  # separate pre-tool text from the final answer
                    after_tool = False
                    wrote_text = True
                    yield chunk.content

        try:
            ai_message = st.write_stream(ai_only_stream())
        except Exception as e:
            ai_message = None
            st.error(f"Something went wrong: {type(e).__name__}: {e}")

        if status_holder["box"] is not None:
            status_holder["box"].update(label="✅ Tool finished", state="complete", expanded=False)

    if ai_message:
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
