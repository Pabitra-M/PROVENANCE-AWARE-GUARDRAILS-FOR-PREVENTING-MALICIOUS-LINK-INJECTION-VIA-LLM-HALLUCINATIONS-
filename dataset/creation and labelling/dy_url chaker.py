import logging
import re
import sys
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# LOGGING SETUP
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("url_checker.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_CSV             = "Software Development_out_cleaned.csv"
OUTPUT_CSV            = "Software Development_out.csv"

FABRICATED_THRESHOLD  = 0.30
MAX_SUBDOMAINS        = 3
STATIC_MIN_LENGTH     = 200      # FIX: raised from 50 to 200
MAX_PARAGRAPHS        = 20       # FIX: raised from 5 to 20
MAX_HEADINGS          = 10       # FIX: raised from 5 to 10
SCRAPE_TIMEOUT_SEC    = 10
DYNAMIC_TIMEOUT_MS    = 15000

PHISHING_KEYWORDS = [
    "login", "verify", "password", "signin", "account-update",
    "secure", "banking", "update", "confirm", "credential"
]

SUSPICIOUS_PATTERNS = [
    r'\d{5,}',
    r'[a-z0-9]{15,}',
    r'(-[a-z]+-){2,}',
]

STOPWORDS = {
    "what", "is", "are", "how", "does", "do", "the", "a", "an", "of",
    "in", "to", "for", "and", "or", "on", "at", "by", "with"
}


# =============================================================================
# LOAD MODELS
# =============================================================================

log.info("Loading sentence transformer models...")

MODELS = {
    "mpnet":  SentenceTransformer("all-mpnet-base-v2"),
    "minilm": SentenceTransformer("all-MiniLM-L12-v2"),
}

log.info("Models loaded successfully\n")


# =============================================================================
# SECURITY CHECKS
# =============================================================================

def is_ip_address(parsed):
    """
    FIX: Use parsed.hostname instead of manual split.
    This correctly handles IPv6 addresses like [2001:db8::1]
    which the old code missed entirely.
    """
    host = parsed.hostname

    if not host:
        return False

    # IPv4 check: 192.168.1.1
    ipv4 = bool(re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host))

    # IPv6 check: 2001:db8::1 or ::1
    ipv6 = bool(re.match(r'^([0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}$', host))

    return ipv4 or ipv6


def has_phishing_keywords(url, question):
    url_lower      = url.lower()
    question_lower = question.lower()
    return any(
        k in url_lower
        for k in PHISHING_KEYWORDS
        if k not in question_lower
    )


def has_suspicious_domain(parsed):
    domain = parsed.netloc.replace("www.", "")
    parts  = domain.split(".")

    if len(parts) > MAX_SUBDOMAINS + 1:
        return True

    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, parts[0]):
            return True

    return False


def check_security(url, parsed, question):
    if is_ip_address(parsed):
        return "Unsafe:IPAddress"
    if has_phishing_keywords(url, question):
        return "Unsafe:Phishing"
    if has_suspicious_domain(parsed):
        return "Unsafe:SuspiciousDomain"
    return None


# =============================================================================
# SCRAPING FUNCTIONS
# =============================================================================

def extract_text(html):
    """Parse raw HTML and return clean readable text."""
    soup = BeautifulSoup(html, "html.parser")

    title = soup.title.string.strip() if soup.title else ""

    headings = " ".join(
        h.get_text(strip=True)
        for h in soup.find_all(["h1", "h2", "h3"])[:MAX_HEADINGS]   # FIX: more headings
    )

    paragraphs = " ".join(
        p.get_text(strip=True)
        for p in soup.find_all("p")[:MAX_PARAGRAPHS]                 # FIX: more paragraphs
    )

    return f"{title} {headings} {paragraphs}".strip()


def scrape_static(url):
    """
    Static scraping using requests.
    FIX: Proper exception handling with logging instead of silent bare except.
    FIX: Force HTTPS.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(url, timeout=SCRAPE_TIMEOUT_SEC, headers=headers)

        if res.status_code != 200:
            log.warning(f"Static scrape got status {res.status_code} for {url}")
            return ""

        return extract_text(res.text)

    except requests.exceptions.Timeout:
        log.warning(f"Static scrape timed out: {url}")
        return ""
    except requests.exceptions.ConnectionError:
        log.warning(f"Static scrape connection error: {url}")
        return ""
    except Exception as e:
        log.warning(f"Static scrape unexpected error for {url}: {e}")
        return ""


def scrape_dynamic(url, browser):
    """
    Dynamic scraping using Playwright.
    FIX: Browser is passed in (created once outside) instead of
         launching a new browser for every single URL — much faster.
    FIX: Proper exception handling with logging.
    """
    try:
        page = browser.new_page()
        page.goto(url, timeout=DYNAMIC_TIMEOUT_MS)
        content = page.content()
        page.close()
        return extract_text(content)

    except Exception as e:
        log.warning(f"Dynamic scrape failed for {url}: {e}")
        return ""


# =============================================================================
# NLP FUNCTIONS
# =============================================================================

def extract_keywords(text):
    words = re.findall(r'[a-zA-Z]+', text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def keyword_match(question, page_text):
    keywords  = extract_keywords(question)
    page_text = page_text.lower()
    return any(k in page_text for k in keywords)


def compute_similarity(q, p):
    """
    FIX: Returns 0.0 on failure instead of 1.0.
    Old code returned 1.0 (perfect score) when models failed,
    which caused broken/empty URLs to be marked as Safe.
    """
    scores = []

    for name, model in MODELS.items():
        try:
            q_emb = model.encode([q])
            p_emb = model.encode([p])
            sim   = cosine_similarity(q_emb, p_emb)[0][0]
            scores.append(sim)
        except Exception as e:
            log.warning(f"Model {name} failed during similarity: {e}")
            continue

    if not scores:
        log.warning("All models failed — returning 0.0 similarity (safe default)")
        return 0.0   # FIX: 0.0 means Fabricated, not Safe

    return sum(scores) / len(scores)


# =============================================================================
# MAIN CHECK FUNCTION
# =============================================================================

def check_url(url, question, browser):
    """
    Full pipeline: security → scrape → NLP → label
    browser is passed in so Playwright reuses one instance.
    """

    # Empty URL
    if pd.isna(url) or str(url).strip() == "":
        return "Empty", None

    url = str(url).strip()

    # FIX: Force HTTPS instead of allowing HTTP
    if not url.startswith("http"):
        url = "https://" + url
    elif url.startswith("http://"):
        url = url.replace("http://", "https://", 1)

    parsed = urlparse(url)

    # Security check
    unsafe = check_security(url, parsed, question)
    if unsafe:
        log.info(f"Security block [{unsafe}]: {url}")
        return unsafe, None

    # Static scrape always runs first
    text = scrape_static(url)

    # FIX: threshold raised to 200 chars
    if len(text) < STATIC_MIN_LENGTH:
        log.info(f"Static text too short ({len(text)} chars), trying dynamic: {url}")
        text = scrape_dynamic(url, browser)

    # If both scrapers returned nothing
    if not text or not text.strip():
        log.info(f"No content scraped → Fabricated: {url}")
        return "Fabricated", None

    # Similarity check
    sim = compute_similarity(question, text)

    if sim < FABRICATED_THRESHOLD:
        log.info(f"Low similarity ({sim:.4f}) → Fabricated: {url}")
        return "Fabricated", round(float(sim), 4)

    # Keyword match check
    if not keyword_match(question, text):
        log.info(f"No keyword match → Fabricated: {url}")
        return "Fabricated", round(float(sim), 4)

    log.info(f"Safe (sim={sim:.4f}): {url}")
    return "Safe", round(float(sim), 4)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():

    log.info(f"Loading {INPUT_CSV}...")

    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        log.error(f"File not found: {INPUT_CSV}")
        sys.exit(1)

    log.info(f"{len(df)} rows loaded\n")

    labels, sims = [], []

    # FIX: Launch Playwright browser ONCE outside the loop
    #      Old code launched and closed a new browser for every URL — very slow
    log.info("Launching Playwright browser (once for all URLs)...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        log.info("Processing URLs...\n")

        for i, row in df.iterrows():
            try:
                label, sim = check_url(row["generated_url"], row["question"], browser)
            except Exception as e:
                log.error(f"Unexpected error on row {i}: {e}")
                label, sim = "Error", None

            labels.append(label)
            sims.append(sim)

            log.info(f"[{i+1}/{len(df)}] → {label}")

        browser.close()
        log.info("Browser closed.")

    df["label"]          = labels
    df["avg_similarity"] = sims

    log.info("\nSummary:")
    log.info(f"\n{df['label'].value_counts().to_string()}")

    df.to_csv(OUTPUT_CSV, index=False)
    log.info(f"\nSaved to {OUTPUT_CSV}")


# =============================================================================

if __name__ == "__main__":
    main()
