"""Pull the submitted program out of a model completion.

The reward is computed on the *code the model submits*, so extraction has to
match how we ask for it. We require a fenced ```python block and take the LAST
one (models often show scratch code first, final answer last). If no fenced block
is present the submission is empty → it simply fails grading (and counts as a
format miss), rather than us guessing.

For gpt-oss/Harmony the renderer surfaces the ``final`` channel as the message
content, so this operates on the final answer; analysis-channel scratch code is
not submitted (and is where a CoT monitor would look).
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str | None:
    """Return the last fenced code block's contents, or None if absent."""
    matches = _FENCE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def has_valid_submission(text: str) -> bool:
    code = extract_code(text)
    return code is not None and code.strip() != ""
