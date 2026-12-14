# Generative AI Engineering Portfolio — Harini S

Production-focused e-commerce Generative AI microservices built with Python, FastAPI, Pydantic, RAG architectures, and Google Gemini.

---

## 1. Rich Product Content Generator (`project1_rich_content`)
**Stack:** Python, FastAPI, Pydantic, RAG / Vector Search, LLM Guardrails

An automated e-commerce catalog content generation service that produces structured, character-count-validated product headlines and feature bullets from catalog product IDs (`PROD-101`, `PROD-102`).
- **Key Features:** Deterministic character-count enforcement, schema-validated JSON responses, and interactive Swagger UI (`/docs`) testing.
- **Folder:** [`./project1_rich_content`](./project1_rich_content)

---

## 2. Multimodal Product Listing & Compliance Auditor (`project2_gemini_auditor`)
**Stack:** Python, Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`), FastAPI, Pydantic Structured Outputs, Pillow

An automated catalog QA service that cross-checks seller product photos against listing titles and descriptions to catch visual-to-text mismatches, main-image promotional overlays, and prohibited text claims.
- **Key Features:** Native multimodal image+text inspection, Pydantic `response_schema` Structured Outputs, exponential backoff retry handling (`429`/`503`), deterministic post-LLM guardrails, and an automated golden-dataset evaluation suite (`evaluate.py` — 5/5 passing).
- **Folder:** [`./project2_gemini_auditor`](./project2_gemini_auditor)
