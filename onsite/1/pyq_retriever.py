"""
pyq_retriever.py — searches pyq_catalog.json by course code, keyword, and session.

Your catalog structure (from README): a list of records like
    {"course_code": "BCS-01", "session": "Dec2024", "pdf_url": "..."}

This does NOT try to solve full semantic search over subject names (e.g. mapping
"Operating Systems" -> "BCS-01" requires a name->code lookup table you don't have
built yet). Instead it matches on:
    1. Exact/partial course code if the query contains one (e.g. "BCS-01 papers")
    2. Session keywords (2024, 2025, june, dec/december)
    3. A crude keyword-in-course-code fallback for common subject abbreviations

This is the minimum viable version. It will not perfectly resolve every subject
name query, but it satisfies the brief's own sample query pattern (code or
clearly-named subject + year) and gives your LangGraph node something real to
call instead of nothing.
"""

import json
import re
from difflib import get_close_matches

SESSION_MAP = {
    "june2025": "June2025",
    "june 2025": "June2025",
    "2025 june": "June2025",
    "dec2025": "Dec2025",
    "december2025": "Dec2025",
    "dec 2025": "Dec2025",
    "december 2025": "Dec2025",
    "dec2024": "Dec2024",
    "december2024": "Dec2024",
    "dec 2024": "Dec2024",
    "december 2024": "Dec2024",
    # bare years default to the December session for that year (both catalogs
    # have a Dec session; June only exists for 2025). This is a stated assumption,
    # document it in your writeup.
    "2025": "Dec2025",
    "2024": "Dec2024",
}

# ---------------------------------------------------------------------------
# NEW — "all sessions" / "some sessions" as valid answers to the
# clarification question, not just a specific session name.
# ---------------------------------------------------------------------------
# When the assistant asks "which session — June2025, Dec2025, or Dec2024?",
# a real user is just as likely to answer "all of them" or "just give me a
# few" as to name one. Both need to count as an ANSWER (so has_explicit_session
# stops re-triggering the same question), just not a specific session.
#
# Checked word-boundary, not substring — a plain substring check on "all"
# would false-positive on "small", "wall", "fall", etc.
_ALL_SESSIONS_PATTERN = re.compile(
    r"\ball\b|\bevery\s?session\b|\beverything\b|\bboth\b|\bany\s?session\b",
    re.IGNORECASE,
)
_SOME_SESSIONS_PATTERN = re.compile(
    r"\bsome\b|\ba\s?few\b|\bfew\b|\ba\s?couple\b|\bsample\b|\bone\s(from|of)\seach\b",
    re.IGNORECASE,
)

# Sentinel values _extract_session() can return instead of a real session
# string. retrieve_pyq() and retrieve_all_for_subject() both check for
# these explicitly.
ALL_SESSIONS = "ALL"
SOME_SESSIONS = "SOME"

# Maps subject name -> actual IGNOU course code(s). Verified against IGNOU's
# real catalog, not guessed abbreviations (a guessed "OS" abbreviation was
# matching unrelated codes like BCOS/BSOS as a false positive substring).
# Extend this list if you have time; each entry needs the REAL code, not a guess.
SUBJECT_CODES = {
    "operating system": ["MCS-022", "MCS-041"],
    "operating systems": ["MCS-022", "MCS-041"],
    "data structure": ["MCS-021"],
    "data structures": ["MCS-021"],
    "database": ["MCS-023"],
    "database management": ["MCS-023"],
    "discrete mathematics": ["MCS-013", "MCS-033"],
    "computer organisation": ["MCS-012"],
    "computer organization": ["MCS-012"],
    "design and analysis of algorithms": ["MCS-031"],
    "object oriented": ["MCS-024", "MCS-032"],
    # Verified against IGNOU's real BCA/MCA syllabus (not guessed):
    # MCS-011 = "Problem Solving and Programming", BCS-031 = "Programming in C++",
    # BCSL-021 = "C Language Programming" lab.
    "programming": ["MCS-011", "BCS-031", "BCSL-021"],
    "problem solving": ["MCS-011"],
    "c programming": ["BCSL-021"],
    "c++": ["BCS-031"],
}

# ---------------------------------------------------------------------------
# NEW — content-question detection
# ---------------------------------------------------------------------------
# A query like "operating systems papers from 2024" wants the LIST of
# matching papers (existing retrieve_pyq() behavior). A query like "what
# was Q3 in the Dec2024 OS paper" wants the paper's CONTENT read and
# answered from. Same subject/session extraction logic resolves which
# paper either way — this function only decides which of the two
# downstream behaviors applies.
#
# Kept as simple keyword/regex matching, same philosophy as
# classifier.py's rule-based layer: specific and narrow rather than
# exhaustive, since the cost of a wrong guess here is just "resolves to
# the list view instead of content view" — not a hard failure.
CONTENT_QUESTION_KEYWORDS = [
    "what was", "what is question", "define", "explain",
    "asked about", "how many marks", "marks for",
    "long answer", "short answer", "answer to question",
]

# Matches "Q3", "Q 3", "question 3", "Question-3" etc.
CONTENT_QUESTION_PATTERN = re.compile(r"\bq(?:uestion)?\s?-?\d+\b", re.IGNORECASE)


def is_content_question(query: str) -> bool:
    """
    True if the query is asking about what's INSIDE a specific paper
    (needs pdf_content.get_paper_text() + LLM generation), False if it's
    asking to find/list matching papers (existing retrieve_pyq() path).
    """
    q = query.lower()
    if CONTENT_QUESTION_PATTERN.search(q):
        return True
    return any(kw in q for kw in CONTENT_QUESTION_KEYWORDS)


# ---------------------------------------------------------------------------
# NEW — subject-wide content search detection
# ---------------------------------------------------------------------------
# A query like "what was Q3 in the Dec2024 MCS-022 paper" (is_content_question
# above) already names ONE specific paper. A query like "give me questions
# related to programming" names a SUBJECT but no specific paper, session, or
# question number, and it isn't asking for the paper LIST either (that's
# "programming question papers from 2024", still just metadata). It wants
# the actual CONTENT of several papers on that subject searched/summarized.
#
# Checked only when is_content_question() is False — a query naming an
# explicit Q-number always resolves to the single-paper path first.
SUBJECT_SEARCH_KEYWORDS = [
    "questions related to", "questions about", "questions on",
    "give me questions", "show me questions", "questions covering",
    "what topics", "topics covered", "kind of questions",
]


def is_subject_search_question(query: str) -> bool:
    """
    True if the query wants papers' CONTENT searched across a whole
    subject (multiple papers), rather than one specific paper's content
    or a plain list-of-papers-by-metadata request.
    """
    q = query.lower()
    return any(kw in q for kw in SUBJECT_SEARCH_KEYWORDS)


def load_catalog(catalog_path: str) -> list[dict]:
    with open(catalog_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_session(query: str) -> str | None:
    q = query.lower()
    for key, session in SESSION_MAP.items():
        if key in q:
            return session
    # No specific session named — check whether the query is explicitly
    # asking for every session, or a representative sample, before giving
    # up and returning None (which triggers the ambiguity clarification).
    if _ALL_SESSIONS_PATTERN.search(q):
        return ALL_SESSIONS
    if _SOME_SESSIONS_PATTERN.search(q):
        return SOME_SESSIONS
    return None


def get_session_choice(query: str) -> str | None:
    """
    Public wrapper around _extract_session(). Returns a real session
    string ('Dec2024', ...), one of the ALL_SESSIONS / SOME_SESSIONS
    sentinels, or None if the query names no session at all.
    """
    return _extract_session(query)


def _extract_course_code(query: str) -> str | None:
    # Matches patterns like BCS-01, ACS-01, MCS101, etc.
    match = re.search(r"\b[A-Za-z]{2,5}-?\d{2,3}\b", query)
    if match:
        return match.group(0).upper().replace(" ", "")
    return None


def _extract_subject_codes(query: str) -> list[str]:
    q = query.lower()
    for phrase, codes in SUBJECT_CODES.items():
        if phrase in q:
            return codes
    return []


def has_explicit_session(query: str) -> bool:
    """True if the query already names a specific session (year/month)."""
    return _extract_session(query) is not None


def available_sessions_for(query: str, catalog: list[dict]) -> list[str]:
    """
    Finds which sessions actually have matching papers for this query's
    subject/code, IGNORING any session mentioned in the query itself.
    Used to detect ambiguity: if a query names no session and matches
    span more than one, the assistant should ask which one before
    dumping every session's papers at once.
    """
    code = _extract_course_code(query)
    subject_codes = _extract_subject_codes(query)

    matched: list[dict] = []
    if code:
        matched = [r for r in catalog if r["course_code"].upper().startswith(code)]
    if not matched and subject_codes:
        matched = [
            r for r in catalog
            if any(r["course_code"].upper().startswith(c) for c in subject_codes)
        ]

    return sorted(set(r["session"] for r in matched))


def retrieve_pyq(query: str, catalog: list[dict], top_k: int = 5) -> list[dict]:
    """
    Returns up to top_k matching PYQ records for the query.
    Filters by session if one is detected, then matches by course code
    (exact substring, then fuzzy) or subject keyword.

    session can also be one of the ALL_SESSIONS / SOME_SESSIONS
    sentinels (see get_session_choice()):
      - ALL_SESSIONS  -> no session filter at all, matched records span
                         every session that has papers (caller should
                         pass a larger top_k for this case, see
                         retrieve_pyq_node in graph.py).
      - SOME_SESSIONS -> no session filter either, but the RESULT is
                         reshaped into a representative sample (up to
                         2 per session) instead of just the first
                         top_k records in catalog order, which would
                         otherwise all come from whichever session
                         happens to appear first in the JSON file.
    """
    session = _extract_session(query)
    code = _extract_course_code(query)
    subject_codes = _extract_subject_codes(query)

    candidates = catalog
    if session and session not in (ALL_SESSIONS, SOME_SESSIONS):
        candidates = [r for r in candidates if r["session"] == session]

    matched: list[dict] = []

    if code:
        # exact/prefix match first (handles ACS-01 vs ACS-01(ORIYA) variants)
        matched = [r for r in candidates if r["course_code"].upper().startswith(code)]

    if not matched and subject_codes:
        # exact prefix match against REAL codes, not a substring guess
        matched = [
            r for r in candidates
            if any(r["course_code"].upper().startswith(c) for c in subject_codes)
        ]

    if not matched and code:
        # fuzzy fallback in case of a typo like "BCS01" vs "BCS-01"
        all_codes = [r["course_code"] for r in candidates]
        close = get_close_matches(code, all_codes, n=top_k, cutoff=0.6)
        matched = [r for r in candidates if r["course_code"] in close]

    if session == SOME_SESSIONS:
        by_session: dict[str, list[dict]] = {}
        for r in matched:
            by_session.setdefault(r["session"], []).append(r)
        sampled: list[dict] = []
        for records in by_session.values():
            sampled.extend(records[:2])  # up to 2 per session, spread not depth
        return sampled[:top_k]

    return matched[:top_k]


# Most-recent-first, used to decide which papers to prioritize when a
# subject search has to cap how many PDFs it downloads/reads.
SESSION_RECENCY_ORDER = ["Dec2025", "June2025", "Dec2024"]


def retrieve_all_for_subject(
    query: str,
    catalog: list[dict],
    max_papers: int = 6,
) -> list[dict]:
    """
    Returns up to max_papers catalog records for a subject-wide content
    search (is_subject_search_question() path), NOT just top_k of a
    ranked list like retrieve_pyq() — this feeds a downstream loop that
    downloads and reads each paper's actual PDF text, so the cap here
    directly controls how many PDFs get fetched.

    max_papers is deliberately small (6, not all ~20-40 that might match
    a subject across 3 sessions x regional-language editions): each
    match triggers a real PDF download + text extraction (possibly OCR),
    so this is a cost control, not just a display limit.
    """
    session = _extract_session(query)
    code = _extract_course_code(query)
    subject_codes = _extract_subject_codes(query)

    candidates = catalog
    if session:
        candidates = [r for r in candidates if r["session"] == session]

    matched: list[dict] = []
    if code:
        matched = [r for r in candidates if r["course_code"].upper().startswith(code)]
    if not matched and subject_codes:
        matched = [
            r for r in candidates
            if any(r["course_code"].upper().startswith(c) for c in subject_codes)
        ]

    # Drop regional-language editions like "ACS-01(ORIYA)" — same content
    # as the base paper, just duplicates the PDF fetch cost for no benefit
    # to an English-language answer.
    matched = [r for r in matched if "(" not in r["course_code"]]

    # Most recent session first, so if we have to cap, we keep the
    # papers most likely to be relevant to a current query.
    matched.sort(key=lambda r: SESSION_RECENCY_ORDER.index(r["session"])
                 if r["session"] in SESSION_RECENCY_ORDER else len(SESSION_RECENCY_ORDER))

    return matched[:max_papers]


if __name__ == "__main__":
    catalog = load_catalog("/Users/nihal/Coding-Work/REPLACE/WITH/REAL/PATH/pyq_catalog.json")

    test_queries = [
        "Operating Systems question papers from 2024",   # -> list
        "BCS-01 papers June 2025",                         # -> list
        "what was Q3 in the Dec2024 MCS-022 paper",        # -> content
        "define deadlock as asked in the OS Dec2024 paper",  # -> content
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print(f"  content question? {is_content_question(q)}")
        results = retrieve_pyq(q, catalog)
        if not results:
            print("  No matches found.")
        for r in results:
            print(f"  {r['course_code']} | {r['session']} | {r['pdf_url']}")