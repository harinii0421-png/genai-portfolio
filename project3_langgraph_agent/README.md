# Stateful LangGraph E-Commerce Listing Creation & Self-Correction Agent

A multi-step agentic catalog workflow built with **LangGraph**, **Pydantic Structured Outputs**, **FastAPI**, and a provider-agnostic LLM factory supporting **AWS Bedrock (`Nova Pro`)** and **Google Gemini (`gemini-3.5-flash-lite`)**.

## Problem Solved
Raw seller product notes are frequently unstructured, missing mandatory attributes, or packed with policy-violating promotional claims. Single-prompt generation often exceeds title character limits or misses brand requirements. This agent models listing creation as a **stateful directed graph with cyclic self-correction**.

## Architecture (`StateGraph`)
1. `extract_specs` Node: Uses Pydantic structured output (`ExtractedSpecs`) to extract brand, product category, color, factual features, and missing attributes from noisy seller notes.
2. `draft_listing` Node: Generates an SEO-compliant title (`<= 80` chars), exact 4 feature bullets (`<= 140` chars each), and a 2-sentence description—incorporating specific QA error feedback on revision loops.
3. `validate_policy` Node: Runs deterministic checks for title character length, brand presence, exact bullet count, and prohibited superlatives (`"best in the world"`, `"#1"`, `"100% guaranteed"`, `"miracle"`).
4. Conditional Edge (`route_after_validation`): Routes failed drafts back to `draft_listing` for automated self-correction (up to 2 revisions) before terminating at `APPROVED` or `NEEDS_HUMAN_REVIEW`.

## Project Structure
- `agent.py`: LangGraph `StateGraph` definition, `get_llm()` multi-provider factory (`bedrock` / `gemini`), Pydantic schemas, and deterministic policy validator.
- `main.py`: FastAPI REST API (`GET /health`, `POST /generate-listing`) with Swagger UI at `/docs`.
- `test_agent.py`: Automated tests verifying both the conditional self-correction routing edge and end-to-end graph execution.

## Quickstart
1. Install dependencies:
   pip install langgraph langchain-google-genai langchain-aws fastapi uvicorn pydantic python-dotenv
2. Configure `.env`:
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_key_here
   # Or for AWS Bedrock Nova Pro:
   # LLM_PROVIDER=bedrock
   # BEDROCK_MODEL_ID=amazon.nova-pro-v1:0
   # AWS_REGION=us-east-1
3. Run automated graph tests:
   python test_agent.py
4. Start the API server:
   uvicorn main:app --reload --port 8002
5. Open http://127.0.0.1:8002/docs in your browser.
