"""
classifier.py — hybrid rule-based + LLM-fallback query classifier.

Depends on llm_fallback.py (must be in the same folder or on the path).

Usage:
    from classifier import route_query
    route = route_query("How do I apply for admission?")
    # -> ("info", "student_services", "How do I apply for admission?")

    route = route_query("Operating Systems papers from 2024")
    # -> ("pyq", "Operating Systems papers from 2024")
"""

from llm_fallback import classify_llm_fallback, VALID_CATEGORIES

# Keyword sets per category. Deliberately small and specific rather than
# exhaustive — the whole point of the hybrid design is that ambiguous or
# unmatched queries fall through to the LLM, so these don't need to cover
# every possible phrasing, just the common/obvious ones.
KEYWORD_MAP = {
    "pyq": [
        "question paper", "question papers", "previous year", "pyq",
        "exam paper", "sample paper", "past paper",
    ],
    "student_services": [
        "admission", "admissions", "exam", "exams", "academic calendar",
        "downloads", "faq", "enrollment", "enrolment", "registration",
        "hall ticket", "result", "grade card", "assignment",
    ],
    "employee_services": [
        "staff", "employee", "house allotment", "harassment committee",
        "staff hospital",
    ],
    "career": [
        "job vacancy", "vacancy", "vacancies", "recruitment", "career",
        "careers", "hiring",
    ],
    "media": [
        "news", "press release", "announcement", "media",
    ],
    "about_us": [
        "about us", "university profile", "regional centre", "regional center",
        "school of study", "schools of study", "history of ignou",
    ],
    "contact_us": [
        "contact", "phone number", "email address", "helpline",
    ],
}


def classify_rule_based(query: str) -> str | None:
    """
    Keyword-set matching per category. Returns the matched category if
    exactly one category matches, or None if zero or multiple categories
    match (ambiguous), signaling that the LLM fallback is needed.
    """
    q = query.lower()
    matched_categories = set()

    for category, keywords in KEYWORD_MAP.items():
        if any(kw in q for kw in keywords):
            matched_categories.add(category)

    if len(matched_categories) == 1:
        return matched_categories.pop()
    return None  # zero matches or multiple conflicting matches -> ambiguous


def classify_query(query: str) -> str:
    """
    Orchestrates rule-based classification with LLM fallback.
    Tries rules first (instant, no API call). Only calls the LLM when
    rules are inconclusive.
    """
    category = classify_rule_based(query)
    if category is not None:
        return category
    return classify_llm_fallback(query)


def route_query(query: str):
    """
    Final routing function for the LangGraph classify_node.
    Returns either:
        ("pyq", query)
        ("info", section, query)
    """
    category = classify_query(query)
    if category == "pyq":
        return ("pyq", query)
    return ("info", category, query)


if __name__ == "__main__":
    # Standalone test — run this file directly before wiring into LangGraph.
    test_queries = [
        "Show me Operating Systems question papers from 2024",   # -> pyq (rule)
        "How do I apply for admission at IGNOU?",                 # -> student_services (rule)
        "career admission requirements",                          # -> ambiguous, LLM fallback
        "What is IGNOU's contact number?",                        # -> contact_us (rule)
        "Tell me about the regional centres",                     # -> about_us (rule)
    ]

    for q in test_queries:
        route = route_query(q)
        print(f"Query: {q}\n  -> {route}\n")