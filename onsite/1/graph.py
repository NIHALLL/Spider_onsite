"""
graph.py — LangGraph orchestration.

    classify_node -> conditional edge -> retrieve_pyq_node
                                       OR answer_from_pdf_node      [NEW]
                                       OR search_subject_papers_node [NEW]
                                       OR retrieve_info_node
                   -> generate_node -> speak_node -> END

Depends on (all in the same folder):
    classifier.py    -> route_query(query)
    pyq_retriever.py -> load_catalog(path), retrieve_pyq(query, catalog),
                         has_explicit_session, available_sessions_for,
                         is_content_question(query),
                         is_subject_search_question(query),           [NEW]
                         retrieve_all_for_subject(query, catalog)      [NEW]
    pdf_content.py    -> get_paper_text(pdf_url, course_code, session)
    retrival.py       -> load_model_and_collection(), retrieve(...)
"""

import os
import requests
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

from classifier import route_query
from pyq_retriever import (
    load_catalog, retrieve_pyq, has_explicit_session,
    available_sessions_for, is_content_question,
    is_subject_search_question, retrieve_all_for_subject,
    get_session_choice, ALL_SESSIONS, SOME_SESSIONS,
)
from pdf_content import get_paper_text
from retrival import load_model_and_collection
from hybrid_retrieval import build_bm25_index, retrieve_hybrid
from tts import synthesize_speech
from stt import transcribe_audio

OLLAMA_URL = "http://localhost:11434/api/generate"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYQ_CATALOG_PATH = os.path.join(SCRIPT_DIR, "pyq_catalog.json")

# Subject-wide content search caps — each matching paper triggers a real
# PDF download + text extraction (possibly OCR), so both of these are
# cost controls, not display limits. See retrieve_all_for_subject().
MAX_SUBJECT_SEARCH_PAPERS = 6
MAX_CHARS_PER_PAPER_IN_CONTEXT = 800

# top_k used by retrieve_pyq_node depending on how the session ambiguity
# was resolved. A specific session or the default (unambiguous) case stays
# small since it's usually one paper's variants; "all sessions" needs room
# for every session, "some" needs enough headroom for retrieve_pyq's
# up-to-2-per-session sampling to actually produce a spread.
TOP_K_DEFAULT = 5
TOP_K_ALL_SESSIONS = 20
TOP_K_SOME_SESSIONS = 6


# ---------------------------------------------------------------------------
# Graph state — the single dict passed between all nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    query: str
    route: Optional[tuple]          # ("pyq", query) or ("info", section, query)
    retrieved_chunks: Optional[list]  # website chunks OR pyq records (list branch only)
    answer: Optional[str]
    audio_path: Optional[str]       # path to synthesized speech output
    needs_clarification: Optional[bool]  # True if PYQ query is missing a session
    available_sessions: Optional[list]   # sessions the assistant would ask about
    # NEW — content-question branch only
    content_question: Optional[bool]  # True if this run took the PDF-content path
    resolved_paper: Optional[dict]    # the single catalog record the question resolved to
    paper_text: Optional[str]         # full extracted text of that paper
    # NEW — subject-wide search branch only
    subject_search: Optional[bool]    # True if this run searched across multiple papers
    subject_papers: Optional[list]    # catalog records matched for the subject
    paper_texts: Optional[list]       # [{"record": ..., "text": ...}, ...] per matched paper


# ---------------------------------------------------------------------------
# Load heavy resources ONCE at module import, not per-request
# ---------------------------------------------------------------------------
print("Loading embedding model and ChromaDB collection...")
_embed_model, _collection = load_model_and_collection()

print("Building BM25 index over website corpus...")
_bm25, _bm25_chunks = build_bm25_index()

print("Loading PYQ catalog...")
_pyq_catalog = load_catalog(PYQ_CATALOG_PATH)


# ---------------------------------------------------------------------------
# Node 1 — classify
# ---------------------------------------------------------------------------
def classify_node(state: AgentState) -> AgentState:
    route = route_query(state["query"])
    return {**state, "route": route}


# ---------------------------------------------------------------------------
# Conditional edge — decides which of FOUR retrieval nodes runs next
# ---------------------------------------------------------------------------
def route_decision(state: AgentState) -> str:
    category, *_ = state["route"]

    if category != "pyq":
        return "retrieve_info"

    # Within pyq, split three ways, checked in order of specificity:
    #   1. Named ONE paper + asking about its content ("what was Q3 in...")
    #   2. Named a SUBJECT, no specific paper, asking about content across
    #      several papers ("give me questions related to programming")
    #   3. Everything else — just wants the list of matching papers
    _, query = state["route"]
    if is_content_question(query):
        return "answer_from_pdf"
    if is_subject_search_question(query):
        return "search_subject_papers"
    return "retrieve_pyq"


# ---------------------------------------------------------------------------
# Node 2a — PYQ list retrieval
# ---------------------------------------------------------------------------
def retrieve_pyq_node(state: AgentState) -> AgentState:
    _, query = state["route"]

    if not has_explicit_session(query):
        sessions = available_sessions_for(query, _pyq_catalog)
        if len(sessions) > 1:
            return {
                **state,
                "retrieved_chunks": None,
                "needs_clarification": True,
                "available_sessions": sessions,
            }

    # has_explicit_session is also True for the ALL_SESSIONS / SOME_SESSIONS
    # sentinels (e.g. user answered the clarification with "all of them" or
    # "just a few"), so this line doesn't just cover named sessions — it's
    # what makes those answers actually take effect instead of re-asking.
    choice = get_session_choice(query)
    if choice == ALL_SESSIONS:
        top_k = TOP_K_ALL_SESSIONS
    elif choice == SOME_SESSIONS:
        top_k = TOP_K_SOME_SESSIONS
    else:
        top_k = TOP_K_DEFAULT

    results = retrieve_pyq(query, _pyq_catalog, top_k=top_k)
    return {**state, "retrieved_chunks": results, "needs_clarification": False}


# ---------------------------------------------------------------------------
# Node 2b — website info retrieval (unchanged)
# ---------------------------------------------------------------------------
def retrieve_info_node(state: AgentState) -> AgentState:
    _, section, query = state["route"]
    results = retrieve_hybrid(
        query, _embed_model, _collection, _bm25, _bm25_chunks,
        k=8, section_filter=section,
    )
    return {**state, "retrieved_chunks": results}


# ---------------------------------------------------------------------------
# Node 2c — PDF content retrieval  [NEW]
# ---------------------------------------------------------------------------
def answer_from_pdf_node(state: AgentState) -> AgentState:
    """
    Resolves the query to exactly ONE paper (reusing the same
    course-code/session extraction as the list branch), then fetches
    that paper's actual text for generate_node to answer from.

    Reuses the existing session-ambiguity clarification: if the query
    doesn't pin down a session and the subject spans multiple sessions,
    we still don't know WHICH single paper to read, so we ask, exactly
    like the list branch does.
    """
    _, query = state["route"]

    if not has_explicit_session(query):
        sessions = available_sessions_for(query, _pyq_catalog)
        if len(sessions) > 1:
            return {
                **state,
                "content_question": True,
                "needs_clarification": True,
                "available_sessions": sessions,
                "paper_text": None,
            }

    # top_k=1 — content answering only makes sense against ONE specific
    # paper, unlike the list branch which is happy to show several.
    matches = retrieve_pyq(query, _pyq_catalog, top_k=1)

    if not matches:
        return {**state, "content_question": True, "paper_text": None}

    record = matches[0]
    text = get_paper_text(record["pdf_url"], record["course_code"], record["session"])

    return {
        **state,
        "content_question": True,
        "resolved_paper": record,
        "paper_text": text,
        "needs_clarification": False,
    }


# ---------------------------------------------------------------------------
# Node 2d — subject-wide PDF content search  [NEW]
# ---------------------------------------------------------------------------
def search_subject_papers_node(state: AgentState) -> AgentState:
    """
    Resolves the query to a SUBJECT (not one paper), pulls up to
    MAX_SUBJECT_SEARCH_PAPERS matching catalog records, downloads and
    extracts each paper's actual text, and hands the collection to
    generate_node to search/summarize across.

    No session-ambiguity clarification here, unlike the single-paper
    branches — a subject search deliberately wants to look across
    sessions (retrieve_all_for_subject sorts most-recent-first and caps
    the count instead of asking which one session).
    """
    _, query = state["route"]

    papers = retrieve_all_for_subject(query, _pyq_catalog, max_papers=MAX_SUBJECT_SEARCH_PAPERS)

    if not papers:
        return {**state, "subject_search": True, "subject_papers": [], "paper_texts": []}

    paper_texts = []
    for record in papers:
        text = get_paper_text(record["pdf_url"], record["course_code"], record["session"])
        # Truncate per paper here, not just in the prompt string later —
        # keeps generate_node simple and keeps the total context bounded
        # regardless of how many papers matched.
        paper_texts.append({"record": record, "text": text[:MAX_CHARS_PER_PAPER_IN_CONTEXT]})

    return {
        **state,
        "subject_search": True,
        "subject_papers": papers,
        "paper_texts": paper_texts,
        "needs_clarification": False,
    }


# ---------------------------------------------------------------------------
# Node 3 — generation
# ---------------------------------------------------------------------------
def generate_node(state: AgentState) -> AgentState:
    query = state["query"]
    is_pyq = state["route"][0] == "pyq"

    # Clarification message is shared between the list branch and the
    # content branch — both hit this the same way, "which session?"
    if is_pyq and state.get("needs_clarification"):
        sessions = state["available_sessions"]
        readable = ", ".join(sessions[:-1]) + f", or {sessions[-1]}" if len(sessions) > 1 else sessions[0]
        answer = (
            f"I found papers across multiple sessions: {readable}. "
            f"Which one would you like — or say 'all' for every session, "
            f"or 'some' for just a few from each?"
        )
        return {**state, "answer": answer}

    # NEW — subject-wide search branch, handled BEFORE content_question
    # and BEFORE the chunks check, since this branch populates neither
    # retrieved_chunks nor paper_text.
    if state.get("subject_search"):
        paper_texts = state.get("paper_texts") or []
        if not paper_texts:
            answer = "I couldn't find any question papers matching that subject in the catalog."
            return {**state, "answer": answer}

        context_parts = [
            f"--- {pt['record']['course_code']} ({pt['record']['session']}) ---\n{pt['text']}"
            for pt in paper_texts
        ]
        context = "\n\n".join(context_parts)
        prompt = f"""Below is the text of several question papers on one subject.
Answer the question using ONLY this text. When you reference a question,
say which paper it came from (course code and session). If none of these
papers contain anything relevant, say so rather than guessing.
Do not use any outside knowledge.

Papers:
{context}

Question: {query}

Answer:"""

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 350},
            },
            timeout=45,
        )
        response.raise_for_status()
        answer = response.json()["response"].strip()
        return {**state, "answer": answer}

    # NEW — content-question branch, handled BEFORE the chunks check
    # below, since this branch never populates retrieved_chunks at all.
    if state.get("content_question"):
        if not state.get("paper_text"):
            answer = "I couldn't find that specific question paper to answer from."
            return {**state, "answer": answer}

        record = state["resolved_paper"]
        prompt = f"""Answer the question using ONLY the text of this question paper.
If the specific question or detail asked about isn't present in this paper's
text, say "I couldn't find that in this paper" rather than guessing.
Do not use any outside knowledge.

Paper: {record['course_code']} ({record['session']})

Paper text:
{state['paper_text']}

Question: {query}

Answer:"""

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 350},
            },
            timeout=30,
        )
        response.raise_for_status()
        answer = response.json()["response"].strip()
        return {**state, "answer": answer}

    # --- everything below this line is unchanged from before ---
    chunks = state["retrieved_chunks"]

    if not chunks:
        answer = "I couldn't find that information in the provided IGNOU resources."
        return {**state, "answer": answer}

    if is_pyq:
        sessions_present = sorted(set(r["session"] for r in chunks))
        if len(sessions_present) > 1:
            # More than one session in the results (the "all"/"some"
            # answers to the clarification question both land here) —
            # group under session headers instead of one flat list, or
            # a 20-row "all sessions" answer is unreadable.
            blocks = []
            for session in sessions_present:
                session_rows = [r for r in chunks if r["session"] == session]
                lines = [f"  - {r['course_code']}: {r['pdf_url']}" for r in session_rows]
                blocks.append(f"{session}:\n" + "\n".join(lines))
            answer = "Here are the matching question papers:\n\n" + "\n\n".join(blocks)
        else:
            lines = [f"- {r['course_code']} ({r['session']}): {r['pdf_url']}" for r in chunks]
            answer = "Here are the matching question papers:\n" + "\n".join(lines)
        return {**state, "answer": answer}

    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"""Answer the question using ONLY the information in the context below.
Give a complete, helpful answer. If the context contains multiple relevant details
(e.g. steps, requirements, links, deadlines) include all of them, not just the
first sentence you find. Write 3-6 sentences where the context supports it.
If the context does not contain the answer, say "I don't have that information
in the provided resources." Do not use any outside knowledge.

Context:
{context}

Question: {query}

Answer:"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 350},
        },
        timeout=30,
    )
    response.raise_for_status()
    answer = response.json()["response"].strip()

    return {**state, "answer": answer}


# ---------------------------------------------------------------------------
# Node 4 — text-to-speech (unchanged)
# ---------------------------------------------------------------------------
def speak_node(state: AgentState) -> AgentState:
    audio_path = synthesize_speech(state["answer"], out_path="response.wav")
    return {**state, "audio_path": audio_path}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify_node)
    graph.add_node("retrieve_pyq", retrieve_pyq_node)
    graph.add_node("retrieve_info", retrieve_info_node)
    graph.add_node("answer_from_pdf", answer_from_pdf_node)
    graph.add_node("search_subject_papers", search_subject_papers_node)  # NEW
    graph.add_node("generate", generate_node)
    graph.add_node("speak", speak_node)

    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify",
        route_decision,
        {
            "retrieve_pyq": "retrieve_pyq",
            "retrieve_info": "retrieve_info",
            "answer_from_pdf": "answer_from_pdf",
            "search_subject_papers": "search_subject_papers",  # NEW
        },
    )
    graph.add_edge("retrieve_pyq", "generate")
    graph.add_edge("retrieve_info", "generate")
    graph.add_edge("answer_from_pdf", "generate")
    graph.add_edge("search_subject_papers", "generate")  # NEW
    graph.add_edge("generate", "speak")
    graph.add_edge("speak", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    test_queries = [
        "Show me Operating Systems question papers from 2024",
        "How do I apply for admission at IGNOU?",
        "what was Q3 in the Dec2024 MCS-022 paper",           # content branch
        "give me questions related to programming",            # NEW — subject-search branch
    ]

    for q in test_queries:
        print(f"\n{'='*60}\nQuery: {q}\n{'='*60}")
        result = app.invoke({
            "query": q, "route": None, "retrieved_chunks": None,
            "answer": None, "audio_path": None,
            "needs_clarification": None, "available_sessions": None,
            "content_question": None, "resolved_paper": None, "paper_text": None,
            "subject_search": None, "subject_papers": None, "paper_texts": None,
        })
        print(f"Route: {result['route']}")
        print(f"Answer:\n{result['answer']}")
        print(f"Audio saved to: {result['audio_path']}")