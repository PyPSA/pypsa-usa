---
name: update-citation
description: Find contributors missing from CITATION.cff and open a PR into develop adding them. Use when the user types /update-citation or asks to add new contributors to the citation file.
disable-model-invocation: true
---

# /update-citation: add new contributors to CITATION.cff

Finds people who have contributed to PyPSA-USA but are not yet in `CITATION.cff`, asks the user, person by person, whether to add them, and opens a PR into `develop` adding the ones approved. Who belongs in the citation is a judgement call, so nobody is added without the user's explicit yes. Run it, and merge its PR, before `/release`, so the release carries the updated citation file.

Invoking `/update-citation` is permission to push the branch and open the PR once the user approves the final entries in step 6.

## Arguments

`/update-citation [--since <tag>|--all]`

- No argument: contributions since the latest release tag, `git describe --tags --abbrev=0 origin/master`.
- `--since <tag>`: a different starting tag.
- `--all`: the full history.

## Step 1: Preflight

- `git status --porcelain` is empty.
- `git fetch origin develop master --tags`.
- `gh auth status` succeeds.
- Look for an open citation PR: `gh pr list --repo PyPSA/pypsa-usa --state open --head citation/ --json number,url`. If there is one, show it and ask whether to update it or stop.

## Step 2: Collect contributors

Contributions land on `develop`; `master` only receives release merges. Collect GitHub logins from:

- PRs merged into `develop` in the range: `gh pr list --repo PyPSA/pypsa-usa --state merged --base develop --search "merged:>=<start tag date>" --json number,author,url --limit 500` (drop the date filter for `--all`). With `--all`, run the same query with `--base master` too: the oldest contributions predate `develop` and were merged into `master`. Keep each login's PR numbers for the PR body.
- Direct commits on `develop` with no PR: `git log <start tag>..origin/develop --no-merges --format=%H`, resolving the login with `gh api repos/PyPSA/pypsa-usa/commits/<sha> --jq .author.login`.
- `Co-authored-by:` trailers in the same commits. A trailer gives only a name and email. If the email is a GitHub noreply address (`<id>+<login>@users.noreply.github.com`), take the login from it; otherwise keep the person as a "co-author, no login" with the trailer name. An entry for someone with no login has names only, no `alias`.

Leave out bots and AI tools: logins ending in `[bot]`, `dependabot`, `pre-commit-ci`, `github-actions`, `renovate`, and trailers with a `noreply@anthropic.com` (or similar AI-assistant) email.

## Step 3: Match against CITATION.cff

Only the top-level `authors:` list counts. Never touch `preferred-citation:`; that is the paper's author list.

For each contributor:

1. **Alias match.** If their login equals an entry's `alias` (ignore case and a leading `@`), they are listed.
2. **Name match.** Otherwise get their profile name with `gh api users/<login> --jq .name`. If it matches an entry's `given-names` + `family-names` (ignoring case and accents), they are listed but have no alias: propose adding `alias: "<login>"` to that entry.
3. **No match.** They are a candidate for review in step 4. Co-authors with no login from step 2 are candidates too.

If there are no candidates and no aliases to add, say so in one line and stop.

## Step 4: Ask, person by person, who to add

Every candidate is a manual decision for the user. Do not add anyone by default, and do not recommend for or against anyone: there is no fixed rule for who belongs in the citation.

For each candidate, show the facts the user needs to decide:

- `@login` and profile name (or the trailer's name and email for a co-author with no login).
- Their merged PRs, as number and title with links (all of them up to 5, then a count).
- Direct commits with no PR, as a count with first and last date.
- First and last contribution date.

Then ask about each person (`AskUserQuestion` with Add / Don't add options works well, a few people per call; otherwise a numbered list the user answers per number). Wait until every candidate has an answer. Only people the user answers "Add" for go on to step 5; list the others in step 6 as "not added" so the decision is visible.

## Step 5: Build the new entries

For each person the user chose to add, from their profile name:

- Two words: first is `given-names`, second is `family-names`.
- More words: all but the last are `given-names`, the last is `family-names`. If a surname particle is present (van, von, de, da, del, della, di, la, le, bin, ibn), start `family-names` at it. Mark these for the user to check.
- Empty, one word, or a handle: add the entry with `alias` only and mark it.

### ORCID

Look for an ORCID for each new entry, and for each existing entry that has no `orcid`. An ORCID iD has the form `0000-0000-0000-000X` (the last character may be `X`); always write it as the URL `https://orcid.org/<id>`.

Take it from the GitHub profile only. GitHub has no ORCID field, but people link it from their profile. Search `gh api users/<login> --jq '.blog, .bio'` and `gh api users/<login>/social_accounts --jq '.[].url'` for `orcid.org/<id>`. A match is the person's own claim: use it, marked "from GitHub profile". Do not search the ORCID registry or elsewhere by name: shared names make a wrong match too likely. With no profile link, leave `orcid` out; the user can add it by hand.

Do not add `affiliation` or `email` unless the user provides them. Match the file's existing style: list items at column 0, quoted values, field order `family-names`, `given-names`, then `orcid` / `alias`:

```yaml
- family-names: "Smith"
  given-names: "Jane"
  alias: "janesmith"
```

## Step 6: Show the final changes and wait for approval

Show:

- The range checked.
- How many contributors are already listed.
- Aliases to add to existing entries.
- New entries exactly as they will be written, with name splits to check marked.
- The candidates the user chose not to add.
- ORCIDs found on GitHub profiles.
- Commits whose author has no GitHub account.

Wait for an explicit yes, and apply any corrections (fixing a name, dropping someone). Adding someone the user declined in step 4 needs their explicit request.

## Step 7: Make the changes and open the PR

1. Branch `citation/add-contributors-YYYY-MM-DD` from `origin/develop`.
2. Edit `CITATION.cff` as text so comments and formatting survive. Add the approved aliases and ORCIDs to existing entries (`orcid` goes before `alias`), and append new entries at the end of the top-level `authors:` list (the list is ordered by contribution, not alphabetically).
3. Validate: `uvx cffconvert --validate`, or at least `python -c "import yaml; yaml.safe_load(open('CITATION.cff'))"`.
4. Run `uv run pre-commit run --files CITATION.cff` and include any hook fixes.
5. Commit `docs: add new contributors to CITATION.cff`, push the branch, and open the PR with `gh pr create --repo PyPSA/pypsa-usa --base develop`. In the body, list each person added (`@login`, and the PRs they contributed), each alias and ORCID added, and any names still to check. Write "No change in produced values." End the body with the attribution footer from the `pr` skill.

This is a metadata-only change: do not run the test suite or wait on CI.

## Step 8: Report back

Give the PR link and how many people and aliases were added. Remind the user to merge it before running `/release`.

## Rules

- Never push to `develop` or `master` directly; always use a PR into `develop`.
- Never add an author the user has not answered "Add" for in step 4, and never add an alias or ORCID the user has not approved in step 6.
- Never remove or reorder existing authors, and never edit their fields other than adding a missing `alias` or `orcid`.
- Never touch `preferred-citation:`.
