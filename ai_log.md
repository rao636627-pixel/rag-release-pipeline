# AI log (AI assistant: Claude)

My request: "Read all carefully then tell me how to do then make files which are ready to submit."
The checks below were run by the AI while preparing the files.

## 1. Action versions
- AI needed: current versions of checkout, setup-python and upload-artifact.
- Risk: versions recalled from memory may be outdated.
- Changed: checked online and used v7.

## 2. Smoke test question
- AI needed: a command with a known answer.
- Wrong option: "What happens during a rollback?" fails to retrieve its source.
- Changed: used "What is a smoke test?" and check for deployment.txt.

## 3. Lint
- AI gave: an evaluation script that failed ruff (E402, E501), which would fail CI.
- Changed: split the long line and ignored E402 for that file.

## 4. Rejected: the provided AI workflow
- It used pull_request_target, write-all and `pytest || true`.
- Changed: see workflow_review.md.

## 5. Test suite
- AI gave: 8 tests with 92% coverage.
- Wrong: mutation testing showed 110 survivors.
- Changed: added stronger tests.

## 6. Coverage report lost on failure (found by my classmate)
- AI gave: a ci.yml whose upload step was skipped when tests failed.
- Wrong: the coverage report was missing exactly when it was useful, and the AI review did not mention it.
- Changed: added `if: ${{ !cancelled() }}` in commit 191e429.
