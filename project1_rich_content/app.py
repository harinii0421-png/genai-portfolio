import os
import re
import json
from contextlib import asynccontextmanager
from typing import List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq

load_dotenv(override=True)

BANNED_PHRASES = [
    "100% waterproof",
    "submersible",
    "indestructible",
    "cures",
    "prevents dehydration",
    "eliminates ear fatigue",
    "miracle",
    "best in the world",
]

# Global references initialized at startup
collection = None
groq_client = None


def ingest_knowledge_base(chroma_collection):
    with open("data/products.json", "r", encoding="utf-8") as f:
        products = json.load(f)
    with open("data/brand_guidelines.txt", "r", encoding="utf-8") as f:
        guidelines_text = f.read()

    documents, metadatas, ids = [], [], []

    for p in products:
        pid = p["product_id"]
        specs_lines = [f"- {k}: {v}" for k, v in p["specs"].items()]
        specs_text = f"Product: {p['title']} by {p['brand']}.\nSpecs:\n" + "\n".join(specs_lines)
        documents.append(specs_text)
        metadatas.append({"product_id": pid, "doc_type": "spec"})
        ids.append(f"{pid}_specs")

        for idx, review in enumerate(p["reviews"]):
            documents.append(f"Customer review for {p['title']}: {review}")
            metadatas.append({"product_id": pid, "doc_type": "review"})
            ids.append(f"{pid}_review_{idx}")

    rules = [r.strip() for r in guidelines_text.split("\n\n") if r.strip()]
    for idx, rule in enumerate(rules):
        documents.append(rule)
        metadatas.append({"product_id": "ALL", "doc_type": "guideline"})
        ids.append(f"guideline_{idx}")

    chroma_collection.upsert(documents=documents, metadatas=metadatas, ids=ids)


def validate_product_content(content: dict) -> dict:
    errors = []
    headline = content.get("headline", "")
    bullets = content.get("feature_bullets", [])

    if not isinstance(headline, str) or not headline.strip():
        errors.append("Missing or empty headline.")
    if not isinstance(bullets, list) or len(bullets) == 0:
        errors.append("Missing feature_bullets list.")
    if len(headline) > 60:
        errors.append(f"Headline too long ({len(headline)} chars > 60 max).")

    for idx, b in enumerate(bullets):
        if len(b) > 150:
            errors.append(f"Bullet {idx+1} too long ({len(b)} chars > 150 max).")

    full_text = (headline + " " + " ".join(bullets)).lower()
    for phrase in BANNED_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", full_text):
            errors.append(f"Compliance violation: contains banned phrase '{phrase}'.")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "headline_chars": len(headline),
        "bullet_chars": [len(b) for b in bullets],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global collection, groq_client
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="ecommerce_rag", embedding_function=ef)
    ingest_knowledge_base(collection)
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    yield


app = FastAPI(title="A+ Rich Content RAG API", version="1.0.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    product_id: str = Field(..., examples=["PROD-101"])
    focus_query: str = Field(..., examples=["water resistance durability battery noise cancellation"])


class ProductCopy(BaseModel):
    headline: str
    feature_bullets: List[str]


class GenerateResponse(BaseModel):
    product_id: str
    is_valid: bool
    headline_chars: int
    bullet_chars: List[int]
    content: ProductCopy


@app.post("/generate-content", response_model=GenerateResponse)
def generate_content_endpoint(req: GenerateRequest):
    results = collection.query(
        query_texts=[req.focus_query],
        n_results=8,
        where={"product_id": {"$in": [req.product_id, "ALL"]}},
    )

    specs, guidelines, reviews = [], [], []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        if meta["doc_type"] == "spec":
            specs.append(doc)
        elif meta["doc_type"] == "guideline":
            guidelines.append(doc)
        elif meta["doc_type"] == "review":
            reviews.append(doc)

    if not specs:
        raise HTTPException(status_code=404, detail=f"Product '{req.product_id}' not found in catalog.")

    system_prompt = """You are an expert e-commerce A+ content copywriter.
You must obey this strict Truth Hierarchy:
1. MANDATORY BRAND GUIDELINES: Never violate any rule.
2. OFFICIAL PRODUCT SPECS: Use ONLY these technical facts.
3. CUSTOMER REVIEWS: Use ONLY to understand customer benefits/tone. NEVER turn a customer review claim into a product feature if it contradicts specs or guidelines.

Return ONLY valid JSON with exact keys:
{
  "headline": "string (60 chars or fewer)",
  "feature_bullets": ["string", "string", "string"]
}"""

    user_prompt = f"""Generate A+ product content for {req.product_id}.

=== MANDATORY BRAND GUIDELINES ===
{chr(10).join(guidelines)}

=== OFFICIAL PRODUCT SPECS ===
{chr(10).join(specs)}

=== CUSTOMER REVIEWS (SENTIMENT ONLY) ===
{chr(10).join(reviews)}
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    generated = json.loads(response.choices[0].message.content)
    validation = validate_product_content(generated)

    if not validation["is_valid"]:
        raise HTTPException(status_code=422, detail={"message": "Guardrail validation failed", "errors": validation["errors"]})

    return GenerateResponse(
        product_id=req.product_id,
        is_valid=validation["is_valid"],
        headline_chars=validation["headline_chars"],
        bullet_chars=validation["bullet_chars"],
        content=ProductCopy(**generated),
    )
