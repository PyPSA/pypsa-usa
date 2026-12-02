---
name: update-citation
description: Find contributors missing from CITATION.cff and open a PR into develop adding them. Use when the user types /update-citation or asks to add new contributors to the citation file.
disable-model-invocation: true
---

# /update-citation: add new contributors to CITATION.cff

Finds people who have contributed to PyPSA-USA but are not yet in `CITATION.cff`, and opens a PR into `develop` adding them. Run it, and merge its PR, before `/release`, so the release carries the updated citation file.

Invoking `/update-citation` is permission to push the branch and open the PR once the user approves the entries in step 5.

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
- `Co-authored-by:` trailers in the same commits. A trailer gives only a name and email, so list these for the user as "co-authors, no login" and add one only if the user supplies the login.

Leave out bots and AI tools: logins ending in `[bot]`, `dependabot`, `pre-commit-ci`, `github-actions`, `renovate`, and trailers with a `noreply@anthropic.com` (or similar AI-assistant) email.

## Step 3: Match against CITATION.cff

Only the top-level `authors:` list counts. Never touch `preferred-citation:`; that is the paper's author list.

For each contributor:

1. **Alias match.** If their login equals an entry's `alias` (ignore case and a leading `@`), they are listed.
2. **Name match.** Otherwise get their profile name with `gh api users/<login> --jq .name`. If it matches an entry's `given-names` + `family-names` (ignoring case and accents), they are listed but have no alias: propose adding `alias: "<login>"` to that entry.
3. **No match.** They are a candidate to add.

If there are no candidates and no aliases to add, say so in one line and stop.

## Step 4: Build the new entries

For each candidate, from their profile name:

- Two words: first is `given-names`, second is `family-names`.
- More words: all but the last are `given-names`, the last is `family-names`. If a surname particle is present (van, von, de, da, del, della, di, la, le, bin, ibn), start `family-names` at it. Mark these for the user to check.
- Empty, one word, or a handle: add the entry with `alias` only and mark it.

### ORCID

Look for an ORCID for each new entry, and for each existing entry that has no `orcid`. An ORCID iD has the form `0000-0000-0000-000X` (the last character may be `X`); always write it as the URL `https://orcid.org/<id>`.

1. **From the GitHub profile.** GitHub has no ORCID field, but people link it from their profile. Search `gh api users/<login> --jq '.blog, .bio'` and `gh api users/<login>/social_accounts --jq '.[].url'` for `orcid.org/<id>`. A match is the person's own claim: use it, marked "from GitHub profile".
2. **From the ORCID registry, as a suggestion only.** For named contributors with no profile ORCID, query the public API (no key needed):

   ```bash
   curl -s -G -H "Accept: application/json" "https://pub.orcid.org/v3.0/expanded-search/" \
     --data-urlencode "q=given-names:<given> AND family-name:<family>" --data-urlencode rows=20
   ```

   The query fields are `given-names` and `family-name` (singular; `family-names` returns an error). The search tokenizes names, so `Daniels-Koch` also matches people named "Daniels" or "Koch": keep only results whose `given-names` and `family-names` equal the contributor's, ignoring case and accents. Each result gives `orcid-id`, the names and `institution-name`.

   Show the remaining candidates (at most 3 per person, with their institutions) for the user to choose from; one exact match is still only a suggestion, since many people share a name. Never write a registry result into the file unless the user picks it in step 5. Skip this for alias-only entries, and say so if more than 3 candidates remain.

Do not add `affiliation` or `email` unless the user provides them. Match the file's existing style: list items at column 0, quoted values, field order `family-names`, `given-names`, then `orcid` / `alias`:

```yaml
- family-names: "Smith"
  given-names: "Jane"
  alias: "janesmith"
```

## Step 5: Show the plan and wait for approval

Show:

- The range checked.
- How many contributors are already listed.
- Aliases to add to existing entries.
- New entries exactly as they will be written, with name splits to check marked.
- ORCIDs found on GitHub profiles, and ORCID registry candidates for the user to pick from (or reject).
- Co-authors with no login, and commits whose author has no GitHub account.

Wait for an explicit yes, and apply any corrections (fixing a name, dropping someone).

## Step 6: Make the changes and open the PR

1. Branch `citation/add-contributors-YYYY-MM-DD` from `origin/develop`.
2. Edit `CITATION.cff` as text so comments and formatting survive. Add the approved aliases and ORCIDs to existing entries (`orcid` goes before `alias`), and append new entries at the end of the top-level `authors:` list (the list is ordered by contribution, not alphabetically).
3. Validate: `uvx cffconvert --validate`, or at least `python -c "import yaml; yaml.safe_load(open('CITATION.cff'))"`.
4. Run `uv run pre-commit run --files CITATION.cff` and include any hook fixes.
5. Commit `docs: add new contributors to CITATION.cff`, push the branch, and open the PR with `gh pr create --repo PyPSA/pypsa-usa --base develop`. In the body, list each person added (`@login`, and the PRs they contributed), each alias and ORCID added (and where each ORCID came from), and any names still to check. Write "No change in produced values." End the body with the attribution footer from the `pr` skill.

This is a metadata-only change: do not run the test suite or wait on CI.

## Step 7: Report back

Give the PR link and how many people and aliases were added. Remind the user to merge it before running `/release`.

## Rules

- Never push to `develop` or `master` directly; always use a PR into `develop`.
- Never add an author, alias or ORCID the user has not approved in step 5. Never pick an ORCID registry candidate on the user's behalf.
- Never remove or reorder existing authors, and never edit their fields other than adding a missing `alias` or `orcid`.
- Never touch `preferred-citation:`.
