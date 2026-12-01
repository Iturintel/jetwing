# Governance

This document describes how decisions are made for **jetwing** (`Iturintel/jetwing`).

## Roles

- **Contributors**: Anyone who submits issues, discussions, pull requests, rules, documentation, or benchmark fixtures.
- **Maintainers**: Listed in [MAINTAINERS.md](MAINTAINERS.md). Maintainers review pull requests, triage issues, cut releases, and enforce the [Code of Conduct](CODE_OF_CONDUCT.md).

## Decision process

### Lazy consensus

Routine changes (bug fixes, documentation improvements, new rules with evidence, engine version updates) use lazy consensus:

1. Open a pull request or issue describing the change and its evidence.
2. Wait for review from at least one maintainer.
3. If no maintainer objects after review and all CI checks pass, a maintainer merges the pull request.

### Architecture Decision Records (ADRs)

Changes that alter core invariants, public CLI commands, `wing.toml` schema versions, dependency boundaries, or security guarantees require an Architecture Decision Record in `docs/adr/`.

Each ADR uses the numbered format `docs/adr/NNNN-short-title.md` with three sections:

- **Context**: The problem, constraints, and facts from upstream or measurements.
- **Decision**: The concrete choice and boundaries.
- **Consequences**: Trade-offs, maintenance obligations, and what becomes harder or easier.

ADRs are proposed via pull request and require approval from a majority of active maintainers before merging.

## Becoming a maintainer

Consistent contributors who demonstrate sound engineering judgment, verify upstream facts from source, and help review issues or pull requests may be invited to become maintainers.

1. Any current maintainer nominates a candidate in a private maintainer discussion or public issue.
2. All current maintainers review the nomination; consensus approves it.
3. Once the nominee accepts, a maintainer adds them to [MAINTAINERS.md](MAINTAINERS.md) and `.github/CODEOWNERS`.

Maintainers who become inactive for 6 months may be moved to emeritus status and can request reinstatement at any time.
