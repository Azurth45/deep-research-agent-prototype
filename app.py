import os
import re
import json
import time
import arxiv
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="Deep Research Agent", page_icon="🔬", layout="wide")


# --- Structured Schemas ---
class ConflictItem(BaseModel):
    aspect: str = Field(description="Technical dimension where papers disagree")
    source_ids: list[int] = Field(description="Numeric IDs of conflicting papers")
    disagreement: str = Field(description="What each paper claims")
    likely_reason: str = Field(description="Engineering reason for the conflict")


class ResearchOutput(BaseModel):
    executive_summary: str
    key_findings: list[str] = Field(description="Findings with inline citations like [1], [2]")
    conflicts: list[ConflictItem] = Field(default_factory=list)
    tradeoffs: list[str]


# --- Tools ---
def fetch_arxiv_papers(query: str, max_results: int = 5) -> list[dict]:
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    papers = []
    for idx, paper in enumerate(client.results(search), start=1):
        papers.append({
            "id": idx,
            "title": paper.title.strip().replace("\n", " "),
            "url": paper.entry_id,
            "published": paper.published.strftime("%Y-%m-%d") if paper.published else "N/A",
            "authors": ", ".join(a.name for a in paper.authors[:3]),
            "summary": paper.summary.strip().replace("\n", " ")[:1200],
        })
    return papers


def verify_citations(text: str, valid_ids: set[int]) -> list[str]:
    cited = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    return [f"Hallucinated citation [{c}] not in retrieved sources." for c in sorted(cited) if c not in valid_ids]


def run_demo_mode(topic: str):
    """Instant mock run so recruiters can test the UI without an API key."""
    time.sleep(1)
    papers = [
        {
            "id": 1,
            "title": f"High-Efficiency Architectures for {topic}",
            "url": "https://arxiv.org/abs/2401.00001",
            "published": "2025-02-14",
            "authors": "A. Chen, R. Patel, S. Kim",
            "summary": "Demonstrates a 38% throughput gain under controlled lab benchmarks using quantized pipelines.",
        },
        {
            "id": 2,
            "title": f"Production Bottlenecks and Failure Modes in {topic}",
            "url": "https://arxiv.org/abs/2409.00002",
            "published": "2025-08-21",
            "authors": "M. Lopez, D. Verma",
            "summary": "Finds throughput gains drop below 10% at scale due to memory bandwidth saturation and tail latency.",
        },
    ]
    output = ResearchOutput(
        executive_summary=f"Current literature on **{topic}** shows strong lab-scale performance gains [1], but production deployments reveal significant memory and latency constraints [2].",
        key_findings=[
            "Quantized pipelines improve lab throughput by up to 38% under uniform workloads [1].",
            "Real-world multi-tenant workloads experience memory bandwidth saturation, cutting net gains under 10% [2].",
        ],
        conflicts=[
            ConflictItem(
                aspect="Throughput Gains at Scale",
                source_ids=[1, 2],
                disagreement="Source [1] reports 38% speedup, whereas Source [2] observes <10% net gain.",
                likely_reason="Source [1] benchmarked isolated single-node runs; Source [2] measured multi-tenant production traffic.",
            )
        ],
        tradeoffs=[
            "Lower precision reduces compute cost [1] but increases tail-latency variance under bursty traffic [2]."
        ],
    )
    return papers, output


# --- UI ---
st.title("🔬 Autonomous Deep Research & Literature Review Agent")
st.caption("Retrieves arXiv papers, cross-references claims, flags source conflicts, and deterministically audits citations.")

with st.sidebar:
    st.header("Settings")
    secret_key = st.secrets.get("GOOGLE_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("Gemini API Key (optional for Demo Mode)", value=secret_key or os.getenv("GOOGLE_API_KEY", ""), type="password")
    num_papers = st.slider("Papers to retrieve", 3, 8, 5)
    demo_mode = st.toggle("Demo Mode (No API Key)", value=not bool(api_key))

topic = st.text_input(
    "Engineering Topic:",
    placeholder="e.g., Solid-state lithium metal batteries vs silicon-anode batteries",
)

if st.button("Run Research Agent", type="primary", disabled=not topic.strip()):
    with st.status("Running agent pipeline...", expanded=True) as status:
        if demo_mode:
            st.write("1. Running in Demo Mode (simulated arXiv + conflict audit)...")
            papers, result = run_demo_mode(topic.strip())
        else:
            st.write("1. Searching arXiv for relevant papers...")
            papers = fetch_arxiv_papers(topic.strip(), max_results=num_papers)
            if not papers:
                st.error("No arXiv papers found for this topic. Try broader engineering keywords.")
                st.stop()
            st.write(f"2. Retrieved {len(papers)} papers. Extracting claims & detecting conflicts...")

            sources_block = "\n\n".join(
                f"[{p['id']}] {p['title']} ({p['published']})\nAbstract: {p['summary']}" for p in papers
            )
            client = genai.Client(api_key=api_key)
            prompt = (
                f"Topic: {topic}\n\nSources:\n{sources_block}\n\n"
                "Synthesize an engineering literature review using ONLY these sources. "
                "Cite inline using [1], [2], etc. Explicitly flag ANY disagreements, differing metrics, "
                "or competing recommendations in `conflicts` rather than silently picking one side."
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ResearchOutput,
                    temperature=0.2,
                ),
            )
            result = ResearchOutput.model_validate_json(response.text)

        st.write("3. Running deterministic citation audit...")
        all_text = result.executive_summary + " " + " ".join(result.key_findings + result.tradeoffs)
        warnings = verify_citations(all_text, {p["id"] for p in papers})
        status.update(label="Research complete!", state="complete", expanded=False)

    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Papers Analyzed", len(papers))
    c2.metric("Conflicts Flagged", len(result.conflicts))
    c3.metric("Citation Audit", "PASS" if not warnings else f"{len(warnings)} Warning(s)")

    for w in warnings:
        st.warning(w)

    tab1, tab2, tab3 = st.tabs(["📄 Literature Review", "⚠️ Detected Conflicts", "📚 Verified Sources"])

    with tab1:
        st.subheader("Executive Summary")
        st.write(result.executive_summary)
        st.subheader("Key Engineering Findings")
        for f in result.key_findings:
            st.markdown(f"- {f}")
        st.subheader("Trade-offs & Open Questions")
        for t in result.tradeoffs:
            st.markdown(f"- {t}")

    with tab2:
        if not result.conflicts:
            st.info("No direct contradictions detected across retrieved papers.")
        for cf in result.conflicts:
            with st.expander(f"{cf.aspect} (Sources {cf.source_ids})", expanded=True):
                st.write(f"**Disagreement:** {cf.disagreement}")
                st.write(f"**Likely Cause:** {cf.likely_reason}")

    with tab3:
        for p in papers:
            st.markdown(f"**[{p['id']}] [{p['title']}]({p['url']})** — *{p['authors']} ({p['published']})*")
            st.caption(p["summary"])
