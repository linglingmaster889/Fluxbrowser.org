import os, json, re, hashlib, time
from collections import deque
from urllib.parse import urljoin, urlparse
import urllib.robotparser as robotparser

import requests
from bs4 import BeautifulSoup

from fastapi import FastAPI, Form, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from whoosh.index import create_in, open_dir
from whoosh.fields import Schema, TEXT, ID
from whoosh.qparser import MultifieldParser
from whoosh import scoring

# ==============================
# CONFIG
# ==============================
INDEX_DIR = "flux_index"
USER_AGENT = "FluxBot/1.0"
SEEDS = [
    "https://www.python.org/",
    "https://example.com/",
]  # add more seeds here
MAX_PAGES = 25  # start small; increase later
PORT = int(os.getenv("PORT", "8000"))  # Render/Railway may set PORT
# OPTIONAL: external AI key if you add an LLM later (not required)
# e.g., export FLUX_AI_KEY=your_key in terminal; see steps below
FLUX_AI_KEY = os.getenv("FLUX_AI_KEY", "")
# ==============================

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")


# ------------------ CRAWLER ------------------
def canonicalize(url: str) -> str:
    try:
        p = urlparse(url)
        return f"{p.scheme}://{p.netloc}{p.path}".rstrip("/") or url
    except:
        return url

def allowed_by_robots(url: str) -> bool:
    try:
        base = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        rp = robotparser.RobotFileParser()
        rp.set_url(base + "/robots.txt")
        rp.read()
        return rp.can_fetch(USER_AGENT, url)
    except:
        return True

def polite_get(url: str) -> str | None:
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=8)
        if r.status_code != 200:
            return None
        if "text/html" not in r.headers.get("content-type", ""):
            return None
        return r.text
    except:
        return None

def clean_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = soup.get_text(" ", strip=True)
    return title, text

def crawl(seeds: list[str], max_pages: int = 25) -> list[dict]:
    q = deque(seeds)
    seen, docs = set(), []
    while q and len(docs) < max_pages:
        url = canonicalize(q.popleft())
        if url in seen:
            continue
        seen.add(url)
        if not allowed_by_robots(url):
            continue
        html = polite_get(url)
        if not html:
            continue
        title, text = clean_text(html)
        if len(text) < 200:  # skip too-short pages
            continue
        docs.append({"url": url, "title": title, "text": text})

        # enqueue outlinks
        soup = BeautifulSoup(html, "lxml")
        for a in soup.find_all("a", href=True):
            link = urljoin(url, a["href"])
            if link.startswith("http"):
                q.append(link)
        time.sleep(0.1)  # be polite
    return docs


# ------------------ INDEX ------------------
def ensure_index():
    schema = Schema(
        url=ID(stored=True, unique=True),
        title=TEXT(stored=True),
        content=TEXT(stored=True),
    )
    if not os.path.isdir(INDEX_DIR):
        os.mkdir(INDEX_DIR)
        return create_in(INDEX_DIR, schema)
    try:
        return open_dir(INDEX_DIR)
    except:
        # if corrupted, rebuild
        for f in os.listdir(INDEX_DIR):
            try:
                os.remove(os.path.join(INDEX_DIR, f))
            except:
                pass
        return create_in(INDEX_DIR, schema)

def build_index():
    ix = ensure_index()
    with ix.searcher() as s:
        if s.doc_count() == 0:
            docs = crawl(SEEDS, MAX_PAGES)
            writer = ix.writer()
            for d in docs:
                writer.add_document(url=d["url"], title=d["title"], content=d["text"])
            writer.commit()
    return ix

IX = build_index()


def flux_search(query: str, limit: int = 10):
    with IX.searcher(weighting=scoring.BM25F()) as s:
        parser = MultifieldParser(["title", "content"], schema=IX.schema)
        q = parser.parse(query)
        results = s.search(q, limit=limit)
        results.fragmenter.charlimit = 300
        return [
            {
                "url": r["url"],
                "title": r.get("title") or r["url"],
                "snippet": r.highlights("content") or r["content"][:240] + "…",
            }
            for r in results
        ]

def ai_overview(results: list[dict]) -> str:
    """
    Local extractive 'AI Overview'—no API needed.
    If you later add a model, you can read FLUX_AI_KEY and call your LLM here.
    """
    if not results:
        return "No overview available."
    text = " ".join((r.get("snippet") or "") for r in results)[:2000]
    # very simple sentence pick
    sents = re.split(r"(?<=[.!?])\s+", text)
    sents = [s.strip() for s in sents if len(s.strip()) > 30]
    return " ".join(sents[:3]) if sents else "No overview available."


# ------------------ ROUTES ------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("static/flux_home.html")

@app.get("/search", response_class=HTMLResponse)
def search(q: str = Query(..., min_length=1), n: int = 10):
    res = flux_search(q, limit=n)
    overview = ai_overview(res)
    items = "".join(
        f"""
        <div class="item">
          <a class="title" href="{r['url']}" target="_blank">{r['title']}</a>
          <div class="url">{r['url']}</div>
          <div class="snippet">{r['snippet']}</div>
        </div>
        """
        for r in res
    )
    return f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Flux · {q}</title>
  <link rel="stylesheet" href="/static/style.css" />
</head>
<body>
  <div class="top">
    <div class="brand">🌌 <span class="accent">FLUX</span></div>
    <form action="/search" method="get" class="bar">
      <input type="text" name="q" value="{q}" placeholder="Search with Flux…" />
    </form>
  </div>
  <div class="wrap">
    <div class="ai">
      <h3>AI Overview</h3>
      <div>{overview}</div>
      <div class="note">Local extractive summary. No tracking.</div>
    </div>
    {items or "<div>No results yet. Try another query.</div>"}
  </div>
</body>
</html>
    """

if __name__ == "__main__":
    # For local dev: http://127.0.0.1:8000
    uvicorn.run(app, host="0.0.0.0", port=PORT)