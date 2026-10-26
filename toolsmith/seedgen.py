"""Generate diverse trace-generation seeds, one per capability + meta-skill.

Templates x slot-fillers -> thousands of varied queries with no API cost. Each
seed is tagged with its capability so the data mix is auditable and balancable.
The GLM --synthesize path (generate_traces) complements this for open-ended
variety; this gives controlled coverage.

  python -m toolsmith.seedgen --n 3000 --out configs/seeds.jsonl
  python -m toolsmith.seedgen --demo
"""
from __future__ import annotations

import argparse
import json
import random

from . import config

# slot pools
TOPICS = ["quantum computing", "the French Revolution", "CRISPR", "the 2008 crash",
          "reinforcement learning", "Roman aqueducts", "black holes", "the printing press",
          "photosynthesis", "the Silk Road", "blockchain consensus", "mRNA vaccines",
          "plate tectonics", "the Manhattan Project", "neural networks", "the Renaissance",
          "dark matter", "the Cold War", "protein folding", "the Industrial Revolution",
          "general relativity", "the Ottoman Empire", "gene therapy", "climate modeling"]
CITIES = ["Tokyo", "Lagos", "São Paulo", "Toronto", "Berlin", "Mumbai", "Cairo", "Oslo",
          "Seoul", "Nairobi", "Lima", "Jakarta", "Warsaw", "Bogotá", "Hanoi", "Helsinki",
          "Karachi", "Santiago", "Accra", "Bangkok", "Melbourne", "Kyiv", "Rabat", "Manila"]
LIBS = ["requests", "pandas", "fastapi", "pytorch", "react", "tokio", "polars", "pydantic",
        "numpy", "flask", "django", "express", "vue", "rails", "spring", "axum",
        "sqlalchemy", "transformers", "langchain", "redis", "kafka", "grpc", "svelte", "nextjs"]
COMPANIES = ["the maker of the Qwen models", "the company behind Linux kernel dev",
             "the largest EV maker", "the owner of the Android OS", "the maker of the iPhone",
             "the largest cloud provider", "the biggest chip foundry", "the top search engine",
             "the largest social network", "the maker of ChatGPT", "the biggest GPU maker"]
ENTITIES = ["the tallest building in the world", "the current UN Secretary-General",
            "the newest Mars rover", "the highest-grossing film of 2025",
            "the fastest supercomputer", "the largest economy by GDP", "the newest Nobel laureate",
            "the most populous country", "the deepest ocean trench", "the largest lake",
            "the current Wimbledon champion", "the longest river"]
UNITS = [("USD", "EUR", 2500), ("km", "miles", 42), ("GB", "MB", 16), ("C", "F", 37),
         ("kg", "lb", 75), ("USD", "JPY", 1000), ("miles", "km", 26), ("F", "C", 98),
         ("EUR", "GBP", 500), ("TB", "GB", 4), ("m", "ft", 100), ("acres", "hectares", 50)]
NUMS = [17, 30, 100, 256, 1000, 42, 7, 365, 512, 9, 21, 144, 2024, 60, 128]
DOMAINS = ["renewable energy", "large language models", "cybersecurity", "cancer immunotherapy",
           "electric vehicles", "space tourism", "quantum cryptography", "supply chains",
           "carbon capture", "gene editing", "autonomous driving", "fusion power",
           "semiconductor manufacturing", "vaccine development", "cloud computing", "robotics",
           "digital privacy", "ocean acidification", "3D printing", "brain-computer interfaces",
           "synthetic biology", "nuclear energy", "food security", "water scarcity"]
PRODUCTS = ["a flagship smartphone", "a mechanical keyboard", "an electric SUV", "a robot vacuum",
            "noise-cancelling headphones", "a mirrorless camera", "a standing desk", "an e-reader",
            "a smartwatch", "a gaming laptop", "a coffee machine", "a drone"]
PLACES = ["Iceland", "Japan", "Kenya", "Peru", "Portugal", "Vietnam", "New Zealand", "Morocco",
          "Norway", "Chile", "Thailand", "Georgia"]

# capability -> (meta_skill, [templates]); {slot} filled from pools
CATEGORIES: dict[str, tuple[str, list[str]]] = {
    "web_lookup": ("retrieve", [
        "What is {entity} right now?",
        "Who is the CEO of {company}?",
        "Look up the latest stable version of {lib} and its release date.",
    ]),
    "multi_hop": ("multi_hop", [
        "Which is larger: the population of {city} or {city2}? Give both numbers.",
        "Who leads {company}, and where did that person go to university?",
        "Find {entity}, then tell me which country it is in and that country's capital.",
    ]),
    "rag_private": ("route", [
        "From our knowledge base, summarize what we know about {topic}.",
        "Search our internal docs for the on-call escalation policy and list the steps.",
        "Retrieve our pricing sheet from the KB and compute the cost for {num} seats.",
    ]),
    "reconcile": ("verify", [
        "Cross-check {entity} between our KB and the web; flag any disagreement.",
        "Our docs and the web may differ on {topic}. Reconcile them and cite both.",
    ]),
    "computation": ("compute", [
        "Compute the {num}th Fibonacci number and verify it two different ways.",
        "How many seconds are in {num} days? Show the calculation.",
        "Convert {amount} {unit_from} to {unit_to} and state the method.",
    ]),
    "data_parse": ("compute", [
        "Parse this CSV 'a,1\\nb,2\\nc,3' and return the sum of the numbers.",
        "Given JSON [{{\"x\":1}},{{\"x\":4}}], compute the mean of x.",
    ]),
    "freshness": ("freshness", [
        "What is the weather in {city} this weekend?",
        "What did {entity} do in the news this week?",
        "What is the current price to convert {amount} {unit_from} to {unit_to}?",
    ]),
    "time_now": ("freshness", [
        "What is today's date and how many days until the end of the year?",
        "How old is {entity} as of right now? Check the current date first.",
        "Is it currently a weekday or weekend, and what time is it in UTC?",
        "How many days ago was the last stable release of {lib}? Get the current time, then look up the release date.",
    ]),
    "code_search": ("route", [
        "Find real-world usages of the {lib} retry decorator across public repos.",
        "Search for how projects configure {lib} logging and summarize the patterns.",
    ]),
    "docs_lookup": ("retrieve", [
        "What are the breaking changes in the newest major release of {lib}?",
        "Show the current recommended way to do auth in {lib}, with a citation.",
    ]),
    "notes_write": ("curate", [
        "Research {topic}, then save a 5-bullet summary to my notes.",
        "Find the key facts about {entity} and write them to the knowledge base.",
    ]),
    "multi_tool": ("route", [
        "Look up {entity} on the web, then compute how many days until its next anniversary.",
        "Find the population of {city}, then estimate seconds lived by an average resident.",
    ]),
    "shell_search": ("route", [
        "Search this repo for every call site of {lib} and list the files.",
        "Find all TODO comments under the current directory and count them.",
        "Use ast-grep to find functions that call {lib}.request and show them.",
    ]),
    "discover_act": ("discover", [
        "Use the right CLI to extract text from a PDF, but check the tool's --help first since you're unsure of the flags.",
        "Convert a Markdown file to HTML with pandoc; look up the exact flags via --help before running.",
        "Use jq to pull the 'name' field from an array of objects, verifying the syntax against jq --help if unsure.",
        "Archive the ./src folder as a tar.gz; if you don't recall tar's flags, read `tar --help` first, then run it.",
        "Count lines of code by language in this repo using a CLI; discover its usage before guessing flags.",
    ]),
    "manpage_lookup": ("discover", [
        "How do I do a case-insensitive recursive search with rg? Check `rg --help` and then run an example.",
        "What is the git command to show the last 5 commits touching {lib}? Confirm syntax via `git log --help` first.",
        "Use curl to send a JSON POST; look up the exact flags with `curl --help` before constructing it.",
    ]),
    "domain_news": ("freshness", [
        "What are the latest developments in {domain} this year?",
        "Summarize recent breakthroughs in {domain} and cite sources.",
        "What happened in {domain} recently that I should know about?",
    ]),
    "domain_compare": ("multi_hop", [
        "Compare progress in {domain} versus {domain2}; which is advancing faster?",
        "How do {domain} and {domain2} relate, and who leads each field?",
    ]),
    "domain_explain": ("route", [
        "Explain the current state of {domain} using retrieved sources, not memory.",
        "What are the main open problems in {domain} right now?",
    ]),
    "product_review": ("verify", [
        "Find recent reviews of {product} and summarize the consensus with citations.",
        "Is {product} worth buying in its latest generation? Cross-check two sources.",
        "Compare {product} against its main competitor using current reviews.",
    ]),
    "travel": ("multi_hop", [
        "What do I need to know before traveling to {place}: visa, weather, currency?",
        "Compare the cost of visiting {place} versus {place2} right now.",
        "What is the best time of year to visit {place}, and what is the weather this month?",
    ]),
    "howto": ("discover", [
        "What is the current recommended way to deploy {lib} to production? Cite docs.",
        "How do I migrate to the latest major version of {lib}? Look up the guide.",
        "Find the official quickstart for {lib} and list the setup steps.",
    ]),
    "finance": ("freshness", [
        "What is the current stock price of the {company} and how did it move this week?",
        "Convert {amount} {unit_from} to {unit_to} at today's rate and cite the source.",
        "What is the current inflation rate where {place} is, and the trend?",
    ]),
    "science_calc": ("compute", [
        "Research the mass of the {entity}, then compute how long light takes to cross it.",
        "Look up the population of {place}, then estimate the annual births at a 1.2% rate.",
    ]),
    "summarize": ("curate", [
        "Find the latest arXiv paper on {domain} and summarize its key contribution.",
        "Retrieve documentation for {lib}, then write me a 3-bullet cheat sheet.",
    ]),
    "extract": ("compute", [
        "Fetch the Wikipedia page for {topic} and extract the three most important dates.",
        "Find {entity} online, then extract its key numeric facts into a table.",
    ]),
    "verify_claim": ("verify", [
        "Is it true that {entity} changed recently? Verify against two independent sources.",
        "Fact-check this: '{topic} was discovered in the 1800s.' Cite evidence.",
    ]),
    "no_tool": ("abstain", [
        "What is the capital of France?",
        "Spell the word 'necessary'.",
        "What is 7 times 8?",
        "Reverse the string 'hello'.",
        "What color do you get mixing blue and yellow?",
    ]),
}


def _fill(rng: random.Random, template: str) -> str:
    amount, uf, ut = 0, "", ""
    unit = rng.choice(UNITS)
    return template.format(
        entity=rng.choice(ENTITIES), entity2=rng.choice(ENTITIES),
        company=rng.choice(COMPANIES), topic=rng.choice(TOPICS),
        city=rng.choice(CITIES), city2=rng.choice(CITIES),
        lib=rng.choice(LIBS), num=rng.choice(NUMS),
        amount=unit[2], unit_from=unit[0], unit_to=unit[1],
        domain=rng.choice(DOMAINS), domain2=rng.choice(DOMAINS),
        product=rng.choice(PRODUCTS), place=rng.choice(PLACES), place2=rng.choice(PLACES),
    )


def generate(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    cats = list(CATEGORIES.items())
    out, seen = [], set()
    attempts, cap = 0, n * 50  # attempt-based cycling -> always terminates
    while len(out) < n and attempts < cap:
        cat, (skill, templates) = cats[attempts % len(cats)]
        attempts += 1
        q = _fill(rng, rng.choice(templates))
        key = (cat, q)
        if key in seen:  # small categories exhaust their unique fills; just skip
            continue
        seen.add(key)
        out.append({"query": q, "capability": cat, "meta_skill": skill})
    return out


def demo() -> None:
    a = generate(50, seed=1)
    b = generate(50, seed=1)
    assert a == b                      # deterministic
    assert len(a) == 50                # terminates + fills the request
    assert len({s["capability"] for s in a}) >= 8   # broad coverage
    # no unfilled template slots survive (literal JSON braces are fine)
    import string
    slots = {n for _, (_, ts) in CATEGORIES.items() for t in ts
             for _, n, _, _ in string.Formatter().parse(t) if n}
    assert not any(f"{{{sl}}}" in s["query"] for s in a for sl in slots)
    print("seedgen demo ok:", len(a), "seeds,", len({s['capability'] for s in a}), "categories")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(config.SEEDS_FILE))
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
        return
    seeds = generate(a.n, a.seed)
    mode = "a" if a.append else "w"
    with open(a.out, mode, encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    from collections import Counter
    dist = Counter(s["capability"] for s in seeds)
    print(f"wrote {len(seeds)} seeds -> {a.out}")
    print("distribution:", dict(dist))


if __name__ == "__main__":
    main()
