# Multimodal Product Listing & Compliance Auditor (Google Gemini API)

An automated e-commerce catalog QA service built with Google Gemini (`gemini-3.5-flash-lite`), the official `google-genai` Python SDK, Pydantic Structured Outputs, Pillow, and FastAPI.

## Problem Solved
In e-commerce catalogs, seller listings frequently fail quality checks due to:
1. Visual-to-Text Mismatches: Product photos contradicting seller text (wrong color, item count, port count, or product category).
2. Main-Image Policy Violations: Promotional banners ("50% OFF!"), badges, or watermarks overlaid on primary product photos.
3. Prohibited Text Claims: Unsubstantiated superlatives or impossible physical claims ("100% waterproof", "no weight", "#1 best").

## Architecture
1. Multimodal Ingestion (FastAPI + python-multipart + Pillow): Validates uploaded product images (.png, .jpg, .webp) in memory alongside seller title and description fields.
2. Cross-Modal Inspection (google-genai + Pydantic): Passes image pixels and listing text together to `gemini-3.5-flash-lite` using `response_schema` to guarantee strictly typed JSON output (`APPROVED`, `NEEDS_REVISION`, or `REJECTED`), wrapped in exponential backoff (`2s -> 4s -> 8s`) for transient `429`/`503` API spikes.
3. Deterministic Post-LLM Guardrails: Enforces a 60-character cap on corrected titles, scans for prohibited phrases, and prevents `APPROVED` status overrides whenever mismatch or policy flags exist.
4. Offline Evaluation Harness (`evaluate.py`): Benchmarks decision accuracy, defect-category recall, zero false positives on clean items, guardrail compliance, and latency across a labeled golden dataset (5/5 passing, ~1.8s non-retry multimodal latency).

## Project Structure
- auditor.py: Pydantic `ListingAuditReport` schema, Gemini multimodal inference with exponential backoff retries, and deterministic Python guardrails.
- main.py: FastAPI REST service (`GET /health`, `POST /audit-listing`) with interactive Swagger UI at `/docs`.
- evaluate.py: Automated offline golden-dataset evaluation suite measuring pass rate and latency.
- create_test_data.py: Generates 5 synthetic test product images covering clean listings, visual mismatches, promo overlays, sparse attributes, and banned text claims.

## Quickstart
1. Install dependencies:
   pip install google-genai pillow fastapi uvicorn python-multipart python-dotenv
2. Add your API key in `.env`:
   GEMINI_API_KEY=your_key_here
3. Generate test images:
   python create_test_data.py
4. Run offline evaluation:
   python evaluate.py
5. Start the API server:
   uvicorn main:app --reload --port 8001
6. Open http://127.0.0.1:8001/docs in your browser.
