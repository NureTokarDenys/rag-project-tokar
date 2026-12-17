"""Download arXiv abstracts through the public API (export.arxiv.org/api/query)."""
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/",
      "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_page(query, start, size):
    params = {"search_query": query, "start": start, "max_results": size,
              "sortBy": "submittedDate", "sortOrder": "ascending"}
    with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(params)}", timeout=120) as r:
        return ET.fromstring(r.read())


def parse_entry(e):
    url = e.findtext("a:id", namespaces=NS)
    return {
        "id": url.rsplit("/abs/", 1)[1],
        "title": e.findtext("a:title", namespaces=NS),
        "summary": e.findtext("a:summary", namespaces=NS),
        "authors": [a.findtext("a:name", namespaces=NS) for a in e.findall("a:author", namespaces=NS)],
        "categories": [c.get("term") for c in e.findall("a:category", namespaces=NS)],
        "primary_category": e.find("arxiv:primary_category", NS).get("term"),
        "published": e.findtext("a:published", namespaces=NS),
        "updated": e.findtext("a:updated", namespaces=NS),
    }


def download(query, page_size, delay, retries=5):
    """All entries of the query, page by page; the API asks for one request every `delay` seconds."""
    entries, start, total = [], 0, None
    while total is None or start < total:
        for attempt in range(retries):
            feed = fetch_page(query, start, page_size)
            total = int(feed.findtext("os:totalResults", namespaces=NS))
            page = feed.findall("a:entry", NS)
            time.sleep(delay)
            # the API sometimes returns an empty page in the middle of the result set; asking again helps
            if page or start >= total:
                break
            print(f"   empty page at {start}, retry {attempt + 1}")
        else:
            raise RuntimeError(f"arXiv API returned no entries at start={start}")
        entries += [parse_entry(e) for e in page]
        start += len(page)
        print(f"   {len(entries)} / {total}")
    return entries, total
