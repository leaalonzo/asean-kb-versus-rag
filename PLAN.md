# ASEAN KB vs RAG — Full Project Plan
### Testing Karpathy's Knowledge Base Approach on ASEAN Equity Research (CFA Lens)

---

## GitHub Repo Structure

```
asean-kb-vs-rag/
├── README.md
├── .env.example
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── bsp/               # BSP Monetary Policy Reports (PDFs)
│   │   ├── amro/              # AMRO Regional Economic Outlook (PDFs)
│   │   └── pse/               # PSE Company Annual Reports (PDFs)
│   ├── processed/             # Cleaned plain-text versions
│   └── knowledge_base/        # Synthesized KB documents (output)
├── src/
│   ├── data/
│   │   ├── fetcher.py         # PDF download + text extraction
│   │   └── preprocessor.py    # Text cleaning + normalization
│   ├── rag/
│   │   ├── embedder.py        # OpenAI text-embedding-3-small
│   │   ├── vectorstore.py     # ChromaDB ingestion + retrieval
│   │   └── pipeline.py        # retrieve → GPT-4o query function
│   ├── kb/
│   │   ├── synthesizer.py     # GPT-4o multi-step KB synthesis
│   │   └── pipeline.py        # KB-as-context → GPT-4o query function
│   └── eval/
│       ├── evaluator.py       # Run both pipelines on all questions
│       └── scorer.py          # GPT-4o-as-judge scoring
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_rag_pipeline.ipynb
│   ├── 03_kb_synthesis.ipynb
│   └── 04_evaluation.ipynb
├── questions/
│   └── cfa_analyst_questions.json
└── results/
    └── comparison_results.csv
```

---

## Key Technical Decisions

**Data sources (all public, no proprietary data):**
- BSP Monetary Policy Reports: bsp.gov.ph
- AMRO Regional Economic Outlook: amro-asia.org
- PSE Edge filings (BDO, SM Prime, Ayala Corp): edge.pse.com.ph
- IMF Philippines Article IV consultation (latest): imf.org

**Stack:**
- LLM: OpenAI GPT-4o (gpt-4o-2024-11-20)
- Embeddings: text-embedding-3-small
- Vector store: ChromaDB (persistent, local)
- PDF parsing: pypdf2 + pdfplumber
- Orchestration: plain Python (no LangChain/LlamaIndex overhead — easier to explain in blog posts)

**RAG setup:** 1024-token chunks, 20% overlap, top-5 retrieval

**KB synthesis approach:**
- Step 1: Extract structured facts per document (GPT-4o)
- Step 2: Synthesize into one master KB document (~12–15k tokens) with sections:
  - Philippine & ASEAN Macro Environment
  - Monetary Policy & Rate Outlook
  - Sector Outlooks (Banking, Property, Conglomerates)
  - Company Profiles (key metrics, risks, narratives)
  - CFA Framework Applications (how to value these companies)
  - Key Risk Factors

**Evaluation:** GPT-4o-as-judge scores each response 1–5 on: Completeness, Reasoning Depth, CFA Alignment, Factual Grounding.

---

## Phase-by-Phase Checklist

### Phase 1 — Setup (Day 1)
- [ ] Create GitHub repo `asean-kb-vs-rag` (public, MIT license)
- [ ] Set up Python 3.11+ virtual environment
- [ ] Create `requirements.txt`:
  ```
  openai>=1.30.0
  chromadb>=0.5.0
  pypdf2>=3.0.0
  pdfplumber>=0.10.0
  pandas>=2.0.0
  jupyter
  python-dotenv
  tiktoken
  tqdm
  ```
- [ ] Create `.env.example` with `OPENAI_API_KEY=your_key_here`
- [ ] Write initial `README.md` with project description + disclaimer ("Personal project using public data only. Views are my own.")

### Phase 2 — Data Collection (Days 2–3)
- [ ] Download 3 BSP Monetary Policy Reports (2023 Q3, 2024 Q1, 2024 Q3) from bsp.gov.ph
- [ ] Download 2 AMRO Regional Economic Outlook reports (2023, 2024) from amro-asia.org
- [ ] Download latest annual reports for 3 PSE companies from PSE Edge:
  - BDO Unibank (banking sector)
  - SM Prime Holdings (real estate / consumer)
  - Ayala Corporation (conglomerate)
- [ ] Download IMF Philippines Article IV 2024 Staff Report from imf.org
- [ ] Write `fetcher.py`: PDF text extraction using pdfplumber (better table handling than pypdf2)
- [ ] Write `preprocessor.py`: strip headers/footers/page numbers, normalize whitespace, segment by document
- [ ] Verify `data/processed/` has 8 clean `.txt` files
- [ ] Notebook: `01_data_collection.ipynb` — show sample extracted text, token counts

### Phase 3 — RAG Pipeline (Days 4–5)
- [ ] `embedder.py`: wrap `openai.embeddings.create()` with batching + retry logic
- [ ] `vectorstore.py`: ChromaDB persistent client, ingest all processed docs with metadata (source, doc_type, date)
- [ ] `pipeline.py`:
  ```python
  def rag_query(question: str, k: int = 5) -> dict:
      chunks = retriever.query(question, n_results=k)
      prompt = build_rag_prompt(question, chunks)
      response = gpt4o(prompt)
      return {"answer": response, "sources": chunks}
  ```
- [ ] Test with 3 sample CFA questions manually — evaluate quality
- [ ] Notebook: `02_rag_pipeline.ipynb` — show chunking strategy, retrieval examples

### Phase 4 — KB Synthesis (Days 6–7)
- [ ] `synthesizer.py`:
  ```python
  def synthesize_to_kb(documents: list[str]) -> str:
      # Step 1: extract structured facts per doc
      facts = [extract_facts(doc) for doc in documents]
      # Step 2: merge into structured KB
      kb = merge_to_knowledge_base(facts, structure=KB_TEMPLATE)
      return kb
  ```
- [ ] Define `KB_TEMPLATE` with clear section headers
- [ ] Run synthesis, save output to `data/knowledge_base/asean_equity_kb.txt`
- [ ] Check token count (target: 12,000–15,000 tokens to fit in GPT-4o context)
- [ ] `pipeline.py`: system prompt = full KB, user message = question → GPT-4o
- [ ] Test with same 3 sample questions — manually compare to RAG output
- [ ] Notebook: `03_kb_synthesis.ipynb` — show KB structure, walkthrough of synthesis steps

### Phase 5 — Evaluation (Days 8–10)
- [ ] Create `questions/cfa_analyst_questions.json` with 20 questions:
  ```json
  [
    {"id": 1, "category": "macro", "question": "What are the key risks to Philippine GDP growth through 2025?"},
    {"id": 2, "category": "macro", "question": "How has BSP monetary policy diverged from Fed policy and what are the implications for Philippine equities?"},
    {"id": 3, "category": "macro", "question": "What ASEAN-level factors should an equity analyst monitor as leading indicators for Philippine market risk?"},
    {"id": 4, "category": "macro", "question": "Describe the transmission mechanism from BSP rate decisions to PSE banking sector earnings."},
    {"id": 5, "category": "macro", "question": "What does the AMRO outlook imply for an investor allocating between ASEAN equity markets?"},
    {"id": 6, "category": "equity", "question": "Apply a dividend discount model framework to BDO Unibank given available data. What are the key assumptions?"},
    {"id": 7, "category": "equity", "question": "What P/B multiple is appropriate for Philippine banks and why? How does it compare to regional peers?"},
    {"id": 8, "category": "equity", "question": "Conduct a DuPont analysis on SM Prime Holdings based on the available information."},
    {"id": 9, "category": "equity", "question": "How would you value Ayala Corporation as a conglomerate discount structure? What discount to NAV is justified?"},
    {"id": 10, "category": "equity", "question": "Compare the investment cases for BDO vs a regional ASEAN bank. What additional data would you need?"},
    {"id": 11, "category": "risk", "question": "What are the top 3 idiosyncratic risks for an investor in Philippine equities vs broader ASEAN EM?"},
    {"id": 12, "category": "risk", "question": "How would a 200bps rise in Philippine sovereign yields affect PSE real estate sector valuations?"},
    {"id": 13, "category": "risk", "question": "Identify key ESG-related risks in the PSE companies reviewed and how they would affect a CFA-standard ESG integration process."},
    {"id": 14, "category": "risk", "question": "What currency risk considerations apply to a USD-denominated investor in Philippine equities?"},
    {"id": 15, "category": "risk", "question": "How does political risk in the Philippines compare to other ASEAN markets for equity investors?"},
    {"id": 16, "category": "comparative", "question": "Compare the quality of financial disclosures across the three PSE companies reviewed. Which provides the most analyst-friendly reporting?"},
    {"id": 17, "category": "comparative", "question": "Rank the three companies by attractiveness for a long-only EM equity fund. Justify using CFA standards."},
    {"id": 18, "category": "comparative", "question": "How do Philippine macroeconomic fundamentals compare to Vietnam and Indonesia for equity allocation purposes?"},
    {"id": 19, "category": "comparative", "question": "What factor exposures (value, growth, quality, momentum) do PSE large caps typically exhibit versus broader ASEAN indices?"},
    {"id": 20, "category": "comparative", "question": "If an analyst had only 2 hours to prepare a research note on Philippine equities for an international investor, which documents from this knowledge base would be most valuable and why?"}
  ]
  ```
- [ ] `evaluator.py`: run all 20 questions through both pipelines, log responses + latency + cost
- [ ] `scorer.py`: GPT-4o-as-judge prompt that scores each response pair
- [ ] Generate `results/comparison_results.csv`
- [ ] Notebook: `04_evaluation.ipynb` — show score distributions, interesting case studies
- [ ] Manually review 5 questions where scores diverge most

### Phase 6 — Content & Publishing (Week 3)
- [ ] Write and publish post series (intro/framing, building the KB, results)
- [ ] Clean up repo, update README with findings, add result screenshots

---

## Notes on Conflict of Interest Safety

- Uses only **public data** (BSP, AMRO, PSE Edge, IMF) — not MSCI indices, not proprietary factor models
- CFA concepts discussed are from **publicly available curriculum frameworks**, not any employer's methodology
- The project is methodological (KB vs RAG as infrastructure comparison) — not investment advice, not index construction
- Framing around "ASEAN equity research" is intentionally different from "index methodology" or "factor models"
