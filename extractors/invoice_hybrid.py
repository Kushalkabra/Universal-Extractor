import re


def extract_invoice_number_regex(text: str):
    match = re.search(r"\d{3}-\d{7}-\d{7}", text)
    return match.group(0) if match else None


def extract_total_amount_regex(text: str):
    patterns = [
        r"(?:grand total|total amount|amount payable|total due)[^\d]{0,20}(\d{1,3}(?:,\d{3})*\.\d{2})",
        r"(?:total)[^\d]{0,10}(\d{1,3}(?:,\d{3})*\.\d{2})",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", ""))

    return None


def score_candidate(value, source, distance=None, context_text: str = ""):
    score = 0

    # Source reliability
    if source == "regex":
        score += 0.9
    elif source == "coordinate":
        score += 0.8
    elif source == "table":
        score += 0.85

    # Value type boost
    if isinstance(value, float):
        score += 0.3
    elif isinstance(value, str) and len(value) > 3:
        score += 0.1

    # Context awareness (VERY IMPORTANT)
    context_lower = (context_text or "").lower()
    if "total" in context_lower or "amount" in context_lower:
        score += 0.3

    # Penalize unrealistic values
    try:
        val = float(value)
        if val > 1000000:
            score -= 0.5
    except Exception:
        pass

    # Distance scoring (for coordinate extraction)
    if distance is not None:
        score += max(0, 1 - distance / 100)

    return score


def select_best(candidates, context_text: str = ""):
    if not candidates:
        return None, 0

    scored = [
        (
            c,
            score_candidate(
                c["value"],
                c["source"],
                c.get("distance"),
                context_text,
            ),
        )
        for c in candidates
    ]

    best = max(scored, key=lambda x: x[1])
    return best[0]["value"], best[1]

