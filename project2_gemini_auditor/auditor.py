import json
import time
from typing import List, Literal
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import BaseModel, Field

load_dotenv(override=True)
client = genai.Client()

MODEL_ID = "gemini-3.5-flash-lite"


class ListingAuditReport(BaseModel):
    compliance_status: Literal["APPROVED", "NEEDS_REVISION", "REJECTED"] = Field(
        description="APPROVED only if zero mismatches and zero policy violations exist."
    )
    visual_text_mismatches: List[str] = Field(
        description="Specific contradictions between what is visible in the photo and what the seller text claims (color, quantity, ports, features)."
    )
    image_policy_flags: List[str] = Field(
        description="Main-image policy violations visible in the photo, such as promotional text overlays, discounts, or watermarks."
    )
    text_policy_flags: List[str] = Field(
        description="Prohibited claims in seller text such as '100% waterproof', 'miracle', or unsubstantiated '#1 best' superlatives."
    )
    extracted_visual_attributes: List[str] = Field(
        description="Objective physical attributes visible in the product image (color, quantity, ports, buttons, shape)."
    )
    corrected_listing_title: str = Field(
        description="A clean, accurate, policy-compliant product title grounded strictly in visible image facts (under 60 characters)."
    )
    image_alt_text: str = Field(
        description="Concise accessibility alt-text describing the actual product photo."
    )


BANNED_PHRASES = ["100% waterproof", "miracle", "best in the world", "#1 best", "50% off"]


def apply_deterministic_guardrails(report: ListingAuditReport) -> dict:
    guardrail_notes = []

    if len(report.corrected_listing_title) > 60:
        report.corrected_listing_title = report.corrected_listing_title[:57].rstrip() + "..."
        guardrail_notes.append("Truncated corrected_listing_title to 60 characters.")

    lower_title = report.corrected_listing_title.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lower_title:
            report.compliance_status = "NEEDS_REVISION"
            guardrail_notes.append(f"Blocked banned phrase in corrected title: '{phrase}'")

    has_issues = (
        len(report.visual_text_mismatches) > 0
        or len(report.image_policy_flags) > 0
        or len(report.text_policy_flags) > 0
    )
    if has_issues and report.compliance_status == "APPROVED":
        report.compliance_status = "NEEDS_REVISION"
        guardrail_notes.append("Overrode status from APPROVED to NEEDS_REVISION due to detected flags.")

    return {
        "audit_report": report.model_dump(),
        "guardrail_notes": guardrail_notes,
        "corrected_title_length": len(report.corrected_listing_title),
    }


def generate_with_retry(img: Image.Image, prompt: str, max_retries: int = 4):
    """Retries transient 503 (high demand) and 429 (rate limit) errors with exponential backoff."""
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=ListingAuditReport,
                ),
            )
        except errors.APIError as e:
            if e.code in (429, 503) and attempt < max_retries - 1:
                wait_seconds = 2 ** (attempt + 1)  # 2s, 4s, 8s
                print(f"   [Retry {attempt + 1}/{max_retries - 1}] Transient API {e.code} error. Waiting {wait_seconds}s...")
                time.sleep(wait_seconds)
            else:
                raise


def audit_pil_image(img: Image.Image, seller_title: str, seller_description: str) -> dict:
    prompt = f"""
You are an expert e-commerce catalog compliance auditor.
Compare the attached product image carefully against the seller's listing text below.

Seller Title: {seller_title}
Seller Description: {seller_description}

Audit Rules:
1. Check visual-to-text accuracy: Verify color, item quantity, port/button counts, and physical design shown in the image against the seller's text.
2. Check main-image policy: Flag any promotional text overlays (e.g., '50% OFF', 'SALE'), badges, or watermarks on the image.
3. Check text policy: Flag prohibited superlatives ('#1 best', 'best in the world') or absolute durability/medical claims ('100% waterproof', 'miracle').
4. Extract objective visual attributes visible in the photo.
5. Write a corrected, policy-compliant product title (strictly under 60 characters) and image alt-text grounded ONLY in what is actually visible in the image.
"""

    response = generate_with_retry(img, prompt)
    parsed_report = ListingAuditReport.model_validate_json(response.text)
    return apply_deterministic_guardrails(parsed_report)


def audit_listing(image_path: str, seller_title: str, seller_description: str) -> dict:
    with Image.open(image_path) as img:
        return audit_pil_image(img, seller_title, seller_description)
