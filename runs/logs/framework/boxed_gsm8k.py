"""GSM8K reward for #81 attempt 8: 1.0 when the last \\boxed{...} equals the ground truth.

Commas, dollar signs and surrounding spaces are removed from the boxed text before an exact
string comparison. Nested braces inside the box are not parsed (no match, reward 0).
"""

import re

_BOX = re.compile(r"\\boxed\{([^{}]*)\}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    boxes = _BOX.findall(solution_str)
    if not boxes:
        return 0.0
    answer = boxes[-1].replace(",", "").replace("$", "").strip()
    return 1.0 if answer == str(ground_truth).replace(",", "").strip() else 0.0
