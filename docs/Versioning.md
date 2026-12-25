# Versioning and Changelog

## Overview

This project uses two files to track releases:

| File | Purpose |
|------|---------|
| `VERSION` | Single source of truth for the current version (read by CMake) |
| `CHANGELOG.md` | Human-readable history of notable changes per release |

## VERSION file

Contains a single line like `0.2.0-dev`.

- The `-dev` suffix marks unreleased development work on `main`.
- CMake reads this file at configure time and strips the suffix to set
  `project(tritonic VERSION X.Y.Z)`.
- Follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

## CHANGELOG.md

Follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

Sections per release:
- **Added** — new features
- **Changed** — changes to existing functionality
- **Fixed** — bug fixes
- **Removed** — removed features
- **Deprecated** — features marked for future removal

Unreleased work goes under the `[Unreleased]` heading at the top.

## Trunk-based model

| Ref | Role |
|-----|------|
| `main` | Always-releasable trunk; the single long-lived branch |
| `feature/*`, `change/*`, `fix/*` | Short-lived topic branches merged into `main` via PR |
| `vX.Y.Z` tags | Immutable release records cut from a verified `main` commit |

## Day-to-day workflow

When merging a PR into `main`, add a line under `[Unreleased]` in the
appropriate section. Example:

```markdown
## [Unreleased]

### Added
- Support for a new model type
```

## Release workflow

Releases are cut directly from a verified `main` commit.

1. **Update VERSION** — remove the `-dev` suffix:
   ```
   0.2.0
   ```

2. **Update CHANGELOG.md** — rename `[Unreleased]` to the new version with
   today's date, and add a fresh empty `[Unreleased]` section:
   ```markdown
   ## [Unreleased]

   ## [0.2.0] - 2026-06-25

   ### Added
   - ...
   ```
   Update the comparison links at the bottom:
   ```markdown
   [Unreleased]: https://github.com/olibartfast/tritonic/compare/v0.2.0...HEAD
   [0.2.0]: https://github.com/olibartfast/tritonic/compare/v0.1.0...v0.2.0
   ```

3. **Commit and tag on `main`:**
   ```
   git tag v0.2.0
   git push origin main --tags
   ```

4. **GitHub Release publication is automatic and mandatory.**
   `.github/workflows/publish-github-release.yml` runs on `vX.Y.Z` tag pushes
   and on `main` pushes. It creates missing GitHub Releases for valid `vX.Y.Z`
   tags from each version's `CHANGELOG.md` section using `GITHUB_TOKEN`.

   Never use `--generate-notes` — it produces commit-based notes that bypass
   the curated `CHANGELOG.md`. The changelog is the single source of truth.

   Every tag must have a corresponding release. There must never be a tag
   visible on GitHub without a matching release entry. If you discover a
   missing release (tag exists, release does not), push `main` after ensuring
   the workflow is present; the workflow validates tags against `main` and
   backfills missing releases.

5. **Prepare the next development version on `main`:**
   Update `VERSION` to the next `-dev` version, commit, and push.
