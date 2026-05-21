    # ASEAN KB vs RAG — Project Brief

## What this project is
Comparing traditional RAG vs Karpathy's knowledge base synthesis approach,
applied to ASEAN equity research data (BSP, AMRO, PSE filings — all public).

## Non-negotiable constraints
- No LangChain, no LlamaIndex — plain Python only
- LLM: OpenAI GPT-4o (gpt-4o-2024-11-20)
- Embeddings: text-embedding-3-small
- Vector store: ChromaDB (persistent, local)
- PDF parsing: pdfplumber
- Python 3.11+

## Current phase
Phase 6 — Content & Publishing (all code phases complete)

## Repo structure
asean-kb-vs-rag/
├── README.md
├── .env.example
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── bsp/
│   │   ├── amro/
│   │   └── pse/
│   ├── processed/
│   └── knowledge_base/
├── src/
│   ├── data/
│   │   ├── fetcher.py
│   │   └── preprocessor.py
│   ├── rag/
│   │   ├── embedder.py
│   │   ├── vectorstore.py
│   │   └── pipeline.py
│   ├── kb/
│   │   ├── synthesizer.py
│   │   └── pipeline.py
│   └── eval/
│       ├── evaluator.py
│       └── scorer.py
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_rag_pipeline.ipynb
│   ├── 03_kb_synthesis.ipynb
│   └── 04_evaluation.ipynb
├── questions/
│   └── cfa_analyst_questions.json
└── results/

## Key design decisions
- RAG: 1024-token chunks, 20% overlap, top-5 retrieval
- KB: multi-step GPT-4o synthesis into ~14k token structured document
- Eval: GPT-4o-as-judge scoring completeness, reasoning depth, factual grounding

## Disclaimer
Personal project, public data only. Views are my own, not my employer's.

## Full plan\nSee @PLAN.md for the complete phase-by-phase checklist and evaluation questions.