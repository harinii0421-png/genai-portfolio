import json
import os
import time
from typing import List, Literal, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv(override=True)


# 1. Multi-Provider LLM Factory (Supports AWS Bedrock Nova Pro or Google Gemini)
def get_llm():
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse

        return ChatBedrockConverse(
            model=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-pro-v1:0"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            temperature=0.2,
        )
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash-lite"),
            temperature=0.2,
            max_retries=4,
        )


# 2. Pydantic Schemas for Structured Node Outputs
class ExtractedSpecs(BaseModel):
    brand: str = Field(description="Brand name if mentioned, otherwise 'Unbranded'.")
    product_type: str = Field(description="Core product category (e.g., 'Wireless Headphones').")
    color: str = Field(description="Color if stated, otherwise 'Not specified'.")
    key_features: List[str] = Field(description="Factual specs extracted from seller notes.")
    missing_critical_info: List[str] = Field(
        description="Important missing details such as dimensions, material, or compatibility."
    )


class ListingDraft(BaseModel):
    title: str = Field(description="SEO-friendly product title strictly under 80 characters.")
    bullet_points: List[str] = Field(
        description="Exactly 4 factual product feature bullet points, each under 140 characters."
    )
    description: str = Field(
        description="Clean, factual 2-sentence product description without exaggerated claims."
    )


# 3. Shared LangGraph State
class ListingAgentState(TypedDict):
    raw_seller_notes: str
    extracted_specs: dict
    draft_title: str
    draft_bullets: List[str]
    draft_description: str
    validation_errors: List[str]
    revision_count: int
    status: str
    execution_trace: List[str]


BANNED_TERMS = ["best in the world", "best in world", "#1", "100% guaranteed", "miracle"]


# 4. Graph Nodes
def extract_specs_node(state: ListingAgentState) -> dict:
    llm = get_llm().with_structured_output(ExtractedSpecs)
    result: ExtractedSpecs = llm.invoke(
        [
            SystemMessage(
                content="Extract objective product specifications from raw seller notes. Do not invent facts."
            ),
            HumanMessage(content=f"Raw Seller Notes:\n{state['raw_seller_notes']}"),
        ]
    )
    trace = list(state.get("execution_trace", []))
    trace.append(f"Node [extract_specs]: Parsed brand='{result.brand}', type='{result.product_type}'")
    return {
        "extracted_specs": result.model_dump(),
        "revision_count": 0,
        "validation_errors": [],
        "execution_trace": trace,
    }


def draft_listing_node(state: ListingAgentState) -> dict:
    llm = get_llm().with_structured_output(ListingDraft)
    specs_json = json.dumps(state["extracted_specs"], indent=2)
    errors = state.get("validation_errors", [])
    revision_num = state.get("revision_count", 0)

    feedback_block = ""
    if errors:
        feedback_block = (
            "\n\nPREVIOUS DRAFT FAILED QA VALIDATION. Fix every issue below:\n- "
            + "\n- ".join(errors)
        )

    result: ListingDraft = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an e-commerce catalog copywriter. Write a factual, policy-compliant product listing. "
                    "Rules: Title MUST be <= 80 characters and include the brand name if known. "
                    "Provide EXACTLY 4 bullet points (each <= 140 chars). "
                    "Never use banned superlatives like 'best in the world', '#1', '100% guaranteed', or 'miracle'."
                )
            ),
            HumanMessage(
                content=(
                    f"Extracted Specs:\n{specs_json}\n\n"
                    f"Original Notes:\n{state['raw_seller_notes']}"
                    f"{feedback_block}"
                )
            ),
        ]
    )

    trace = list(state["execution_trace"])
    attempt_label = "Initial draft" if revision_num == 0 else f"Revision #{revision_num}"
    trace.append(f"Node [draft_listing]: Generated {attempt_label} ('{result.title[:45]}...')")

    return {
        "draft_title": result.title,
        "draft_bullets": result.bullet_points,
        "draft_description": result.description,
        "execution_trace": trace,
    }


def validate_policy_node(state: ListingAgentState) -> dict:
    errors = []
    title = state["draft_title"]
    bullets = state["draft_bullets"]
    description = state["draft_description"]
    brand = state["extracted_specs"].get("brand", "Unbranded")

    # Rule 1: Title character cap
    if len(title) > 80:
        errors.append(f"Title length is {len(title)} chars; must be <= 80 characters.")

    # Rule 2: Brand consistency in title
    if brand.lower() != "unbranded" and brand.lower() not in title.lower():
        errors.append(f"Brand '{brand}' must appear in the product title.")

    # Rule 3: Exact bullet count & length
    if len(bullets) != 4:
        errors.append(f"Expected exactly 4 bullet points, got {len(bullets)}.")
    for idx, b in enumerate(bullets, start=1):
        if len(b) > 140:
            errors.append(f"Bullet #{idx} is {len(b)} chars; must be <= 140 characters.")

    # Rule 4: Banned claims check across all generated text
    combined_lower = f"{title} {' '.join(bullets)} {description}".lower()
    for term in BANNED_TERMS:
        if term in combined_lower:
            errors.append(f"Remove prohibited promotional phrase: '{term}'.")

    trace = list(state["execution_trace"])
    if not errors:
        trace.append("Node [validate_policy]: PASSED all QA checks -> APPROVED")
        return {
            "validation_errors": [],
            "status": "APPROVED",
            "execution_trace": trace,
        }

    new_rev = state.get("revision_count", 0) + 1
    trace.append(
        f"Node [validate_policy]: FAILED ({len(errors)} error(s)) -> Routing to revision #{new_rev}"
    )
    return {
        "validation_errors": errors,
        "revision_count": new_rev,
        "status": "NEEDS_HUMAN_REVIEW" if new_rev >= 2 else "REVISING",
        "execution_trace": trace,
    }


# 5. Conditional Edge Router (Creates the Agentic Self-Correction Cycle)
def route_after_validation(state: ListingAgentState) -> Literal["draft_listing", "__end__"]:
    if len(state["validation_errors"]) == 0:
        return END
    if state["revision_count"] < 2:
        return "draft_listing"
    return END


# 6. Compile the LangGraph State Machine
def build_listing_graph():
    workflow = StateGraph(ListingAgentState)

    workflow.add_node("extract_specs", extract_specs_node)
    workflow.add_node("draft_listing", draft_listing_node)
    workflow.add_node("validate_policy", validate_policy_node)

    workflow.add_edge(START, "extract_specs")
    workflow.add_edge("extract_specs", "draft_listing")
    workflow.add_edge("draft_listing", "validate_policy")
    workflow.add_conditional_edges(
        "validate_policy",
        route_after_validation,
        {
            "draft_listing": "draft_listing",
            END: END,
        },
    )

    return workflow.compile()


listing_agent = build_listing_graph()


def run_listing_agent(raw_seller_notes: str) -> dict:
    start = time.perf_counter()
    final_state = listing_agent.invoke({"raw_seller_notes": raw_seller_notes})
    elapsed = round(time.perf_counter() - start, 2)
    return {
        "status": final_state["status"],
        "revisions_used": final_state["revision_count"],
        "latency_seconds": elapsed,
        "extracted_specs": final_state["extracted_specs"],
        "final_listing": {
            "title": final_state["draft_title"],
            "bullet_points": final_state["draft_bullets"],
            "description": final_state["draft_description"],
        },
        "remaining_errors": final_state["validation_errors"],
        "execution_trace": final_state["execution_trace"],
    }


if __name__ == "__main__":
    sample_notes = (
        "sony wh1000xm5 wireless noise cancelling headphones black color "
        "30 hour battery life multipoint bluetooth best in the world #1 sound quality"
    )
    print("RUNNING LANGGRAPH LISTING AGENT...")
    output = run_listing_agent(sample_notes)
    print(json.dumps(output, indent=2))
