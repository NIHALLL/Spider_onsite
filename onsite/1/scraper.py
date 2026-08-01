import requests
from bs4 import BeautifulSoup
import json
import time

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

session = requests.Session()
session.headers.update(HEADERS)

SECTION_URLS = {
    "about_us": [
        "https://www.ignou.ac.in/pages/2",
        "https://www.ignou.ac.in/pages/20",
        "https://www.ignou.ac.in/pages/22",
        "https://www.ignou.ac.in/pages/25",
    ],
    "student_services": [
        "https://www.ignou.ac.in/pages/50",
        "https://www.ignou.ac.in/pages/51",
        "https://www.ignou.ac.in/pages/54",
        "https://www.ignou.ac.in/pages/64",
    ],
    "employee_services": [
        "https://www.ignou.ac.in/pages/205",
        "https://www.ignou.ac.in/pages/219",
        "https://www.ignou.ac.in/pages/218",
    ],
    "career": [
        "https://www.ignou.ac.in/announcement/Career?nav=5",
    ],
    "media": [
        "https://www.ignou.ac.in/announcement/MediaRelease?nav=210",
    ],
    "contact_us": [
        "https://www.ignou.ac.in/pages/1",
    ],
}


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


def extract_text(html: str) -> str:
    """
    Pulls readable body content out of a page, dropping nav/header/footer
    noise. Also drops exact-duplicate blocks (same tag text appearing more
    than once on the page) — some IGNOU pages render duplicate DOM
    containers (mobile/desktop variants), which otherwise doubles content.
    Used for every section EXCEPT contact_us.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["nav", "header", "footer", "script", "style"]):
        tag.decompose()

    text_blocks = []
    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text_blocks.append(tag.get_text(strip=True))

    filtered_blocks = []
    for block in text_blocks:
        if len(block) > 20:
            filtered_blocks.append(block)

    # Dedup while preserving order: keep first occurrence of each exact
    # string, drop any repeat.
    seen = set()
    deduped_blocks = []
    for block in filtered_blocks:
        if block not in seen:
            seen.add(block)
            deduped_blocks.append(block)

    return "\n".join(deduped_blocks)


def extract_contact_info(html: str) -> str:
    """
    Contact Us content lives inside the footer, which extract_text() strips
    out for every other section. This is a separate, deliberately narrow
    extractor that ONLY runs for the contact_us section.
    """
    soup = BeautifulSoup(html, "html.parser")
    footer = soup.find("footer")
    if footer is None:
        return ""
    return footer.get_text(separator="\n", strip=True)


def build_website_corpus(section_urls: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Scrapes every URL in every section and returns a section-keyed corpus."""
    corpus = {}
    for section, urls in section_urls.items():
        print(f"Scraping section: {section}")
        section_blocks = []
        for url in urls:
            try:
                html = fetch_page(url)
                text = extract_contact_info(html) if section == "contact_us" else extract_text(html)
                section_blocks.append({"url": url, "text": text})
                print(f"  {url} -> {len(text)} chars")
            except Exception as e:
                print(f"  SKIPPED {url}: {e}")
            time.sleep(1)
        corpus[section] = section_blocks
    return corpus


if __name__ == "__main__":
    corpus = build_website_corpus(SECTION_URLS)
    with open("website_content.json", "w") as f:
        json.dump(corpus, f, indent=2)
    total_chars = sum(len(b["text"]) for section in corpus.values() for b in section)
    print(f"Done. {total_chars} characters scraped across {len(SECTION_URLS)} sections.")