"""
pyq_scraper.py

Scrapes the IGNOU Previous Year Question Paper listing pages and builds
a structured catalog: one row per course code per session.

This catalog is the PYQ retrieval module's only dependency downstream.
No embeddings, no LLM calls happen here. Pure structured extraction.
"""
# pyq
import requests
from bs4 import BeautifulSoup
import json
import time

PYQ_SOURCES = {
    "June2025": "https://www.ignou.ac.in/studentService/download/questionPapers/June2025",
    "Dec2025": "https://www.ignou.ac.in/studentService/download/questionPapers/Dec2025",
    "Dec2024": "https://www.ignou.ac.in/studentService/download/questionPapers/Dec2024",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

session = requests.Session()
session.headers.update(HEADERS)


def fetch_page(url: str, retries: int = 3) -> str:
    """Downloads raw HTML, retrying on transient connection failures."""
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=15)
            response.raise_for_status()
            return response.text
        except requests.exceptions.RequestException as e:
            if attempt == retries:
                raise
            wait = attempt * 2
            print(f"  attempt {attempt} failed ({e}), retrying in {wait}s...")
            time.sleep(wait)


def parse_pyq_table(html: str, session_label: str) -> list[dict]:
    """
    Extracts every row of the PYQ table into a list of dicts, e.g.
        {"course_code": "BCS-012", "session": "Dec2024", "pdf_url": "https://..."}
    """
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")

    if table is None:
        print(f"  WARNING: no <table> found on {session_label} page")
        return []

    rows = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if len(cells) < 4:
            continue

        course_code = cells[1].get_text(strip=True)
        pdf_link_tag = cells[3].find("a")
        pdf_url = pdf_link_tag["href"] if pdf_link_tag else None

        rows.append({
            "course_code": course_code,
            "session": session_label,
            "pdf_url": pdf_url,
        })

    return rows


def build_catalog(sources: dict[str, str]) -> list[dict]:
    """Scrapes all three sessions and merges them into one flat catalog."""
    catalog = []
    for session_label, url in sources.items():
        print(f"Fetching {session_label}...")
        html = fetch_page(url)
        rows = parse_pyq_table(html, session_label)
        print(f"  -> {len(rows)} rows found")
        catalog.extend(rows)
        time.sleep(1)
    return catalog


if __name__ == "__main__":
    catalog = build_catalog(PYQ_SOURCES)
    with open("pyq_catalog.json", "w") as f:
        json.dump(catalog, f, indent=2)
    print(f"Done. Scraped {len(catalog)} papers across {len(PYQ_SOURCES)} sessions.")