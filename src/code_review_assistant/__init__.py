"""Code Review Assistant: reviews pull requests with the prompt + model that the eval gate guards.

The assistant has no prompt or model of its own. It loads `prompts/code_review/` and
`config/models.yaml` from the default branch and calls them through the same
`LLMDirectTarget` the eval harness scores, so a prompt/model swap reaches the assistant
only after it passed `eval-gate` and was merged.

  cra review  --diff pr.diff ...        review a diff (optionally post it to the PR)
  cra harvest --repo owner/name ...     collect 👎-reacted review comments as golden-set candidates
"""

MARKER = "<!-- cra "
