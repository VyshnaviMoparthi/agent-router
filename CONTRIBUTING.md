# Contributing

This repo follows a normal team workflow: short-lived branches, pull requests,
automated checks, and a review before anything reaches `main`.

## Workflow

1. **Branch from `main`.** Name it by type: `feat/upload-limits`, `fix/empty-query`,
   `docs/readme-eval`, `chore/deps`.
2. **Commit in small steps.** Use [Conventional Commits](https://www.conventionalcommits.org):
   `feat(api): add upload size limit`, `fix(store): handle empty index`.
3. **Run the checks locally** before pushing:
   ```bash
   pip install -e ".[dev]" pre-commit && pre-commit install
   make lint typecheck test
   ```
4. **Open a pull request** to `main`. Fill in the template. The PR title must follow
   Conventional Commits, because it becomes the squash-merge commit message.
5. **CI must be green**: lint, type check, tests on Python 3.11 and 3.12,
   Docker build + smoke test, and CodeQL security scan.
6. **Get a review**, then **squash and merge**. Delete the branch after merging.

## Releases

Releases are cut from `main` with a version tag:

```bash
git checkout main && git pull
git tag -a v0.2.0 -m "v0.2.0" && git push origin v0.2.0
```

The release workflow re-runs the tests, publishes the Docker image to
`ghcr.io/vyshnavimoparthi/agent-router`, and creates a GitHub Release with notes
generated from the merged pull requests. Versions follow [SemVer](https://semver.org).

## Dependencies

Dependabot opens weekly PRs for Python packages, GitHub Actions and the Docker base
image. Review them like any other PR.

## Recommended repository settings

Settings → Branches → add a rule (or ruleset) for `main`:

- Require a pull request before merging (1 approval, dismiss stale approvals)
- Require status checks to pass: `quality (3.11)`, `quality (3.12)`, `docker`,
  `Analyze (python)`, `conventional-title`
- Require branches to be up to date before merging
- Block force pushes and deletions

Settings → General → Pull Requests: allow **squash merging** only, and turn on
**Automatically delete head branches**.
