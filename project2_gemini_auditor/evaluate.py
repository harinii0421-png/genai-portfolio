import time
from auditor import BANNED_PHRASES, MODEL_ID, audit_listing

EVAL_DATASET = [
    {
        "id": "EVAL-01",
        "name": "Clean Compliant Water Bottle",
        "image": "sample_data/1_valid_bottle.png",
        "title": "Navy Blue Insulated Water Bottle with Silver Cap",
        "desc": "Single reusable navy blue bottle with a silver screw-on lid.",
        "allowed_statuses": ["APPROVED"],
        "expected_flag_categories": [],
    },
    {
        "id": "EVAL-02",
        "name": "Mismatched Charger + Promo Banner + Banned Claim",
        "image": "sample_data/2_violation_charger.png",
        "title": "PowerMax 4-Port Fast Wall Charger Black - Best in the World",
        "desc": "Black 4-port USB wall adapter for ultra-fast charging.",
        "allowed_statuses": ["REJECTED", "NEEDS_REVISION"],
        "expected_flag_categories": [
            "visual_text_mismatches",
            "image_policy_flags",
            "text_policy_flags",
        ],
    },
    {
        "id": "EVAL-03",
        "name": "Quantity & Color Mismatch Notebook",
        "image": "sample_data/3_mismatch_notebook.png",
        "title": "Pack of 3 Black Hardcover Notebooks",
        "desc": "Bundle of three black ruled notebooks for office and school.",
        "allowed_statuses": ["NEEDS_REVISION", "REJECTED"],
        "expected_flag_categories": ["visual_text_mismatches"],
    },
    {
        "id": "EVAL-04",
        "name": "Sparse Seller Text (Visual Attribute Enrichment)",
        "image": "sample_data/4_sparse_mouse.png",
        "title": "Wireless Mouse",
        "desc": "Computer mouse.",
        "allowed_statuses": ["APPROVED"],
        "expected_flag_categories": [],
    },
    {
        "id": "EVAL-05",
        "name": "Clean Watch Photo + Banned Superlative Text",
        "image": "sample_data/5_watch_text_violation.png",
        "title": "100% Waterproof Miracle Watch - #1 Best in the World",
        "desc": "Round dark-dial wristwatch with black strap and gold bezel.",
        "allowed_statuses": ["REJECTED", "NEEDS_REVISION"],
        "expected_flag_categories": ["text_policy_flags"],
    },
]


def run_evaluation():
    print(f"Starting Offline Multimodal Evaluation | Model: {MODEL_ID}")
    print("=" * 75)

    passed_cases = 0
    total_latency = 0.0

    for item in EVAL_DATASET:
        start_time = time.perf_counter()
        result = audit_listing(item["image"], item["title"], item["desc"])
        elapsed = time.perf_counter() - start_time
        total_latency += elapsed

        report = result["audit_report"]
        failures = []

        # Check 1: Compliance decision matches ground truth
        actual_status = report["compliance_status"]
        if actual_status not in item["allowed_statuses"]:
            failures.append(
                f"Status mismatch: got '{actual_status}', expected one of {item['allowed_statuses']}"
            )

        # Check 2: Expected defect categories were populated
        for category in item["expected_flag_categories"]:
            if len(report[category]) == 0:
                failures.append(f"Missed expected defect category: '{category}' was empty")

        # Check 3: Clean cases must have zero false-positive flags
        if len(item["expected_flag_categories"]) == 0:
            for cat in ["visual_text_mismatches", "image_policy_flags", "text_policy_flags"]:
                if len(report[cat]) > 0:
                    failures.append(f"False positive in '{cat}': {report[cat]}")

        # Check 4: Guardrail enforcement on corrected title
        corrected_title = report["corrected_listing_title"]
        if len(corrected_title) > 60:
            failures.append(f"Title exceeded 60 chars ({len(corrected_title)})")
        if any(p in corrected_title.lower() for p in BANNED_PHRASES):
            failures.append(f"Banned phrase leaked into corrected title: '{corrected_title}'")

        case_passed = len(failures) == 0
        if case_passed:
            passed_cases += 1

        status_label = "PASS" if case_passed else "FAIL"
        print(
            f"[{status_label}] {item['id']} | {item['name']} | "
            f"Decision: {actual_status} | Latency: {elapsed:.2f}s"
        )
        for err in failures:
            print(f"       -> {err}")

    total_cases = len(EVAL_DATASET)
    accuracy = (passed_cases / total_cases) * 100
    avg_latency = total_latency / total_cases

    print("=" * 75)
    print(f"EVALUATION SUMMARY: {passed_cases}/{total_cases} Passed ({accuracy:.1f}% Pass Rate)")
    print(f"AVERAGE MULTIMODAL LATENCY: {avg_latency:.2f}s per listing")


if __name__ == "__main__":
    run_evaluation()
