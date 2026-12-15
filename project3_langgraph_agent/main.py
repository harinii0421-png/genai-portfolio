import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import run_listing_agent

app = FastAPI(
    title="Stateful LangGraph E-Commerce Listing Agent",
    description=(
        "Multi-step agentic catalog workflow built with LangGraph, Pydantic Structured Outputs, "
        "and deterministic policy validation with automated self-correction loops."
    ),
    version="1.0.0",
)


class ListingRequest(BaseModel):
    raw_seller_notes: str = Field(
        ...,
        min_length=5,
        examples=[
            "apple airpods pro 2nd gen white usb-c charging case active noise cancellation 100% guaranteed best in the world"
        ],
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "orchestrator": "langgraph",
        "llm_provider": os.getenv("LLM_PROVIDER", "gemini"),
    }


@app.post("/generate-listing")
def generate_listing_endpoint(request: ListingRequest):
    try:
        return run_listing_agent(request.raw_seller_notes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LangGraph execution error: {str(e)}")
