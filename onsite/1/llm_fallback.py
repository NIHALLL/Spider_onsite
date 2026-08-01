import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
VALID_CATEGORIES = ["pyq", "student_services", "employee_services",
                    "career", "media", "about_us", "contact_us"]


def classify_llm_fallback(query: str) -> str:
    """
    Called only when classify_rule_based() returns None (no clear keyword
    match, or ambiguous match across categories). Asks llama3.2 running
    locally via Ollama to pick the single best-fit category.
    """
    prompt = f"""You are a query classifier for an IGNOU university assistant.
Classify the user's query into exactly ONE of these categories:

pyq - previous year question papers
student_services - admissions, exams, academic calendar, downloads, FAQs
employee_services - staff hospitals, house allotment, harassment committee
career - job vacancies, recruitment
media - news, press releases, announcements
about_us - university profile, regional centres, schools of study
contact_us - contact info, phone, email

Query: "{query}"

Respond with ONLY the category name, nothing else."""

    response = requests.post(
        OLLAMA_URL,
        json={"model": "llama3.2", "prompt": prompt, "stream": False},
        timeout=15,
    )
    response.raise_for_status()

    raw_output = response.json()["response"].strip().lower()

    # Guard against the model returning something outside our known set
    # (extra words, wrong casing, hallucinated category) — fall back to
    # a safe default rather than crashing the pipeline.
    if raw_output in VALID_CATEGORIES:
        return raw_output
    return "student_services"  # safest default: most general-info queries land here
