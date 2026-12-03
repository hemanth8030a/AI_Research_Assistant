from ddgs import DDGS
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_MODEL


def search_web(topic, depth="Standard"):
    """Fetch live web results using the free open-source ddgs library."""
    max_results_map = {
        "Quick": 4,
        "Standard": 7,
        "Deep": 12,
    }
    max_results = max_results_map.get(depth, 7)

    citations = []
    seen_urls = set()
    evidence_blocks = []

    with DDGS() as ddgs:
        results = list(ddgs.text(topic, max_results=max_results))

    for idx, item in enumerate(results, start=1):
        url = item.get("href", "")
        title = item.get("title", "Source")
        snippet = item.get("body", "")

        if url and url.startswith(("https://", "http://")) and url not in seen_urls:
            citations.append({
                "title": title or "Source",
                "url": url,
            })
            seen_urls.add(url)
            evidence_blocks.append(
                f"[{idx}] Title: {title}\nURL: {url}\nSummary: {snippet}"
            )

    return "\n\n".join(evidence_blocks), citations


def conduct_research(topic, depth="Standard"):
    if not GROQ_API_KEY:
        raise ValueError(
            "Groq API key is missing. Get a free key at console.groq.com and add it to .env."
        )

    # 1. Gather free web search evidence
    search_context, citations = search_web(topic, depth=depth)

    if not search_context:
        raise RuntimeError(
            f"No web search results found for topic: {topic}"
        )

    # 2. Call Groq's OpenAI-compatible endpoint with an open-source model
    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
    )

    prompt = f"""
    You are an expert AI research assistant.

    Research topic:
    {topic}

    Research depth:
    {depth}

    Retrieved Web Search Evidence:
    {search_context}

    Your responsibilities:
    1. Understand the research topic.
    2. Identify important subtopics and research questions.
    3. Synthesize evidence exclusively from the retrieved sources above.
    4. Compare findings and identify important insights.
    5. Avoid unsupported claims and fabricated facts.
    6. Mention uncertainty when information is insufficient.
    7. Do not invent references or URLs—only cite URLs provided in the evidence.

    Generate a professional research report using this structure:

    # Research Report

    ## 1. Executive Summary

    ## 2. Introduction

    ## 3. Research Objectives

    ## 4. Key Findings

    ## 5. Detailed Analysis

    ## 6. Benefits and Opportunities

    ## 7. Challenges and Limitations

    ## 8. Future Scope

    ## 9. Conclusion

    ## 10. References

    Write a detailed, clear, well-organized report.
    """

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are an objective, thorough research analyst."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )

    report = response.choices[0].message.content or ""

    if not report.strip():
        raise RuntimeError(
            "Model returned an empty research report."
        )

    return report, citations