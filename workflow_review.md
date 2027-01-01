# Review of the AI-written workflow

| # | Problem | Risk | Fix |
|---|---|---|---|
| 1 | `pull_request_target` | Runs with the base repository's secrets and token for pull requests, including from forks | Use `pull_request` |
| 2 | `permissions: write-all` | A compromised step can change code, releases and packages | `contents: read` |
| 3 | Checks out the PR head with `allow-unsafe-pr-checkout: true` | Turns off checkout's protection, then installs and tests untrusted code in a privileged run | Remove `ref` and the flag |
| 4 | PR title placed directly inside `run` | A crafted title can inject shell commands | Remove it, or pass it through `env` and quote it |
| 5 | Prints `secrets.API_KEY` | Secrets leak into logs; masking is not a reliable protection | Never print secrets; tests need none |
| 6 | `some-user/setup-tool@main` | Unknown code that can change at any time | Remove it, or review it and pin a full commit SHA |
| 7 | `pytest \|\| true` | Failing tests still pass the check | `pytest` |
| 8 | No Python version or timeout | Results change with the runner image; a hung job wastes time | `setup-python` and `timeout-minutes` |

## Corrected workflow

```yaml
name: ci
on: pull_request
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: pytest
```
