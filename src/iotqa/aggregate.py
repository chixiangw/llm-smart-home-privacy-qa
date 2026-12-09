"""Rules that turn the three responses to one prompt into one answer (majority vote).

The two rules differ only in how they break ties; both are the rules of the original query code.
"""


def majority_with_context(n_yes: int, n_no: int, n_unknown: int) -> str:
    """Rule for the Policy, Manual, and Combined conditions.

    Yes if Yes outnumbers No and is at least Unknown; No if No outnumbers both Yes and Unknown;
    otherwise Unknown (for example, one Yes, one No, and one Unknown gives Unknown).
    """
    if n_yes > n_no and n_yes >= n_unknown:
        return "Yes"
    if n_no > n_yes and n_no > n_unknown:
        return "No"
    return "Unknown"


def majority_no_context(n_yes: int, n_no: int, n_unknown: int) -> str:
    """Rule for the No Context condition.

    Yes if Yes is at least No and at least Unknown; No if No is at least Yes and at least
    Unknown; otherwise Unknown (for example, one Yes, one No, and one Unknown gives Yes).
    """
    if n_yes >= n_no and n_yes >= n_unknown:
        return "Yes"
    if n_no >= n_yes and n_no >= n_unknown:
        return "No"
    return "Unknown"


def classify(text: str) -> str:
    """Map one raw response to Yes, No, Unknown, or Others, as the original query code did.

    The checks are case-sensitive substring tests in this order: "Yes", "No", "Unknown".
    """
    text = text or ""
    for label in ("Yes", "No", "Unknown"):
        if label in text:
            return label
    return "Others"
