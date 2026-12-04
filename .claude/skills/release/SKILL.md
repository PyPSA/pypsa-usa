---
name: release
description: Prepare a PyPSA-USA release: release notes PR into develop, the develop-to-master release PR, and a draft GitHub release. Use when the user types /release or asks to cut or prepare a release.
disable-model-invocation: true
---

# /release: prepare a PyPSA-USA release

This skill prepares a release but never publishes it. It ends with a **draft** GitHub release. Publishing the draft creates the tag, and the Zenodo GitHub integration then archives it under the concept DOI `10.5281/zenodo.10815964`. The human publishes, in the GitHub UI or with `gh release edit <tag> --draft=false`.

Invoking `/release` is permission to push branches and open the PRs below once the user approves the plan in step 4. Merging those PRs is always left to the user.

## How a release flows here

Work lands on `develop`; `master` only receives releases. A release is three stages, and each ends with something the user must merge or publish:

1. **Release-notes PR into `develop`** (branch `release/vX.Y.Z`): adds the `## vX.Y.Z (YYYY-MM-DD)` section to `docs/source/release-notes.md` and updates `CITATION.cff`. Example: #820.
2. **Release PR, `develop` into `master`**, titled `` `vX.Y.Z` Release Candidate ``. Example: #821.
3. **Draft GitHub release** `vX.Y.Z`, targeting the `master` merge commit.

Running `/release` again picks up where the last run stopped. Work out the stage first:

- No `release/vX.Y.Z` PR yet: start at step 1.
- That PR is open: report it and stop.
- It is merged but `origin/master` does not contain it: go to stage 2 (step 6).
- `origin/master` contains it and there is no `vX.Y.Z` release: go to stage 3 (step 7).

## Arguments

`/release [major|minor|patch|<version>]`

- No argument: infer the bump (step 2) and confirm it with the user.
- An explicit version such as `1.1.0` or `1.1.0rc1` is used as given, after checking it is valid PEP 440 and higher than the last tag. Tags use a `v` prefix.

## Step 1: Preflight

Stop with a clear message if any check fails:

- `git status --porcelain` is empty.
- `git fetch origin develop master --tags`.
- `gh auth status` succeeds.
- The last release is `git describe --tags --abbrev=0 origin/master`, and `gh release list --repo PyPSA/pypsa-usa -L 1` agrees.

## Step 2: Gather the changes

- PRs merged into `develop` since the last release: `gh pr list --repo PyPSA/pypsa-usa --state merged --base develop --search "merged:>=<last release date>" --json number,title,author,labels,url --limit 300`.
- Commits: `git log <last tag>..origin/develop --no-merges --pretty=format:'%h %s (%an)'`, to catch anything that bypassed a PR.
- If nothing changed, say so and stop.

Infer the bump when none was given, and always confirm it:

- **major**: anything that breaks existing user configs or workflows (renamed or removed config keys, rules or outputs; `!:` or `BREAKING CHANGE`; a `breaking` label).
- **minor**: new features, config options or data sources.
- **patch**: fixes, docs and maintenance only.

## Step 3: Check CITATION.cff and draft the notes

**Citation.** Check for an open `citation/` PR (`gh pr list --repo PyPSA/pypsa-usa --state open --head citation/`), and check that every non-bot PR author from step 2 is in `CITATION.cff`'s top-level `authors:`, matched as `/update-citation` does (alias, then name). If someone is missing or a citation PR is open, list them and recommend running `/update-citation` (or merging its PR) first. Carry on only on an explicit yes.

**Docs release notes** (`docs/source/release-notes.md`). Insert `## vX.Y.Z (YYYY-MM-DD)` above the previous release. Follow that file's style: a short intro saying what users migrating from the last release will notice, then themed `###` sections (for example Breaking changes, Workflow, Configuration, Correctness fixes, Data, Documentation), each item a bolded one-line summary followed by what changed and what users need to do, linking to docs pages with `{doc}`. Write for model users, not maintainers: leave out internal refactors and CI.

**GitHub release body.** Use GitHub's generated format, as for earlier releases:

```
## What's Changed
* <PR title> by @<login> in https://github.com/PyPSA/pypsa-usa/pull/<n>

## New Contributors
* @<login> made their first contribution in https://github.com/PyPSA/pypsa-usa/pull/<n>

**Full Changelog**: https://github.com/PyPSA/pypsa-usa/compare/<last tag>...vX.Y.Z
```

`gh api repos/PyPSA/pypsa-usa/releases/generate-notes -f tag_name=vX.Y.Z -f target_commitish=master -f previous_tag_name=<last tag>` produces this; regenerate it in step 7 once `master` holds the release. Add a link to the docs release notes at the top. Fold bot PRs into one line.

## Step 4: Show the plan and wait for approval

Show the last and new version, the bump reason, the full docs release notes, the changes to `CITATION.cff`, and the three stages still to come. Wait for an explicit yes, and apply any edits the user asks for.

## Step 5: Stage 1, the release-notes PR into develop

1. Branch `release/vX.Y.Z` from `origin/develop`.
2. Add the release-notes section.
3. In `CITATION.cff`, set `version: X.Y.Z` (no `v`) and `date-released: YYYY-MM-DD` (add the field after `version:` if missing). Do not change any author list.
4. `uv run pre-commit run --files docs/source/release-notes.md CITATION.cff`, and include any hook fixes.
5. Commit `docs: release notes for vX.Y.Z`, push, and open the PR with `gh pr create --repo PyPSA/pypsa-usa --base develop`. The body says "No change in produced values." and ends with the attribution footer from the `pr` skill.
6. Stop. Tell the user to merge it and rerun `/release`. If the release date slips past the date in the notes, update both dates before merging.

## Step 6: Stage 2, the release PR from develop into master

1. Check that `origin/develop` contains the merged release-notes commit.
2. Open `gh pr create --repo PyPSA/pypsa-usa --base master --head develop --title '`vX.Y.Z` Release Candidate'`. The body links the docs release notes and lists the PRs included.
3. Report the PR and its checks, but do not wait on CI. Stop, and tell the user to merge it (as a merge commit, not a squash) and rerun `/release`.

## Step 7: Stage 3, the draft GitHub release

1. Find the merge commit on `origin/master` (`git log origin/master -1 --format=%H` after the fetch) and check it contains the release-notes commit.
2. Generate the body (step 3) into the scratchpad directory, and add the docs release-notes link at the top.
3. Create the draft:

   ```bash
   gh release create vX.Y.Z --repo PyPSA/pypsa-usa \
     --draft \
     --target <master merge sha> \
     --title "vX.Y.Z" \
     --notes-file <scratchpad>/release-notes-vX.Y.Z.md \
     [--prerelease]   # for a/b/rc versions
   ```

4. Do not create or push the tag. A draft release creates its tag on publish, so nothing fires early.

## Step 8: Report back

- The draft release URL, the version and the bump reason.
- Anyone missing from `CITATION.cff` that the user chose to release without.
- That publishing the draft creates the tag and triggers the Zenodo archive.

## Rules

- Never publish a release, push a tag, or upload to PyPI.
- Never push to `develop` or `master` directly, never force-push, and never merge a PR.
- Never edit an author list in `CITATION.cff`; that is `/update-citation`'s job.
- Release notes and citation changes are docs-only: do not run the test suite.
- If anything is ambiguous (the bump, the stage, a missing contributor), ask rather than guess.
