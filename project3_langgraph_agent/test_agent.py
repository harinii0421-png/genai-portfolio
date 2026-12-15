from agent import (
    BANNED_TERMS,
    route_after_validation,
    run_listing_agent,
    validate_policy_node,
)
from langgraph.graph import END


def test_self_correction_routing():
    """Verifies that policy failures route back to draft_listing until max revisions."""
    bad_state = {
        "raw_seller_notes": "Samsung Galaxy S24 Ultra Titanium Gray",
        "extracted_specs": {"brand": "Samsung"},
        "draft_title": "A" * 95 + " #1 Best Smartphone",  # >80 chars, missing Samsung, banned '#1'
        "draft_bullets": ["Only one bullet"],  # Needs 4 bullets
        "draft_description": "Great phone.",
        "validation_errors": [],
        "revision_count": 0,
        "status": "",
        "execution_trace": [],
    }

    after_first_check = validate_policy_node(bad_state)
    assert len(after_first_check["validation_errors"]) >= 3
    assert after_first_check["revision_count"] == 1
    assert route_after_validation(after_first_check) == "draft_listing"

    # Simulate second consecutive failure -> should stop at END for human review
    after_first_check["draft_title"] = bad_state["draft_title"]
    after_first_check["draft_bullets"] = bad_state["draft_bullets"]
    after_first_check["draft_description"] = bad_state["draft_description"]
    after_first_check["extracted_specs"] = bad_state["extracted_specs"]

    after_second_check = validate_policy_node(after_first_check)
    assert after_second_check["revision_count"] == 2
    assert after_second_check["status"] == "NEEDS_HUMAN_REVIEW"
    assert route_after_validation(after_second_check) == END
    print("[PASS] test_self_correction_routing: Conditional cycle & max-revision cap verified.")


def test_end_to_end_agent():
    """Runs the full compiled LangGraph workflow on noisy seller notes."""
    result = run_listing_agent(
        "logitech mx master 3s wireless mouse graphite usb-c 8k dpi quiet clicks best in the world"
    )
    assert result["status"] == "APPROVED"
    listing = result["final_listing"]
    assert len(listing["title"]) <= 80
    assert "logitech" in listing["title"].lower()
    assert len(listing["bullet_points"]) == 4

    full_text = f"{listing['title']} {' '.join(listing['bullet_points'])} {listing['description']}".lower()
    for term in BANNED_TERMS:
        assert term not in full_text

    print(f"[PASS] test_end_to_end_agent: Approved in {result['latency_seconds']}s.")


if __name__ == "__main__":
    test_self_correction_routing()
    test_end_to_end_agent()
