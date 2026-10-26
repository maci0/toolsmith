"""In-container network tool dispatcher (netbox image).

Invoked as: python /app/run_tool.py <tool> <json-args>
Prints a JSON payload to stdout. argv delivery -> no shell, no injection.
Search backend selected by TS_SEARCH_BACKEND env (duckduckgo|tavily|brave).
"""
import json
import os
import sys
from datetime import datetime, timezone

import requests


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def web_search(args):
    query = args["query"]
    n = int(args.get("max_results", 5))
    backend = os.environ.get("TS_SEARCH_BACKEND", "duckduckgo")

    if backend == "tavily":
        key = os.environ["TAVILY_API_KEY"]
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": key, "query": query, "max_results": n},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json().get("results", [])
        return {"fetched_at": _now(),
                "results": [{"title": d.get("title"), "url": d.get("url"), "snippet": d.get("content")} for d in data]}

    if backend == "brave":
        key = os.environ["BRAVE_API_KEY"]
        r = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": key, "Accept": "application/json"},
            params={"q": query, "count": n},
            timeout=15,
        )
        r.raise_for_status()
        web = r.json().get("web", {}).get("results", [])
        return {"fetched_at": _now(),
                "results": [{"title": d.get("title"), "url": d.get("url"), "snippet": d.get("description")} for d in web]}

    # keyless default. timeout is mandatory: without it a throttled/slow DDG
    # response hangs the blocking NetPool exec_run forever and stalls a whole RL
    # run (seen as netbox containers stuck for hours).
    from ddgs import DDGS

    with DDGS(timeout=12) as ddg:
        results = list(ddg.text(query, max_results=n))
    return {"fetched_at": _now(),
            "results": [{"title": d.get("title"), "url": d.get("href"), "snippet": d.get("body")} for d in results]}


def web_fetch(args):
    url = args["url"]
    if not url.startswith(("http://", "https://")):
        raise ValueError("url must be absolute http(s)")
    # browser-like UA: many sites 403 a bare bot UA, costing grounded fetches
    ua = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
          "Chrome/126.0 Safari/537.36")
    r = requests.get(url, timeout=15, headers={"User-Agent": ua}, allow_redirects=True)
    r.raise_for_status()
    import trafilatura

    text = trafilatura.extract(r.text) or ""
    return {"url": url, "fetched_at": _now(), "text": text[:20000], "truncated": len(text) > 20000}


DISPATCH = {"web_search": web_search, "web_fetch": web_fetch}


def main():
    tool, raw = sys.argv[1], sys.argv[2]
    args = json.loads(raw)
    try:
        payload = DISPATCH[tool](args)
        print(json.dumps(payload, ensure_ascii=False))
    except Exception as e:  # surface a clean tool error to the caller
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        sys.exit(1)


if __name__ == "__main__":
    main()
