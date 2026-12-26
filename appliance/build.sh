#!/usr/bin/env bash
# Usage: appliance/build.sh <tag> [context-only]
# Builds the official image of BASE_COMMIT with the vllm/ files changed since that commit.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source appliance/base.env
tag=${1:?tag}
[ -z "$(git status --porcelain -- vllm appliance)" ] || { echo "commit your changes first" >&2; exit 1; }
git merge-base --is-ancestor "$BASE_COMMIT" HEAD || { echo "HEAD is not based on $BASE_COMMIT" >&2; exit 1; }

# Only Python and JSON files under vllm/, edited or added: anything compiled, renamed or removed needs a real
# image build. setup.py only matters to a wheel, .github to CI.
other=$(git diff --no-renames --name-status "$BASE_COMMIT" HEAD -- . ':!appliance' ':!tests' ':!setup.py' ':!.github' \
  | grep -vE '^[AM][[:space:]]+vllm/.*\.(py|json)$' || true)
[ -z "$other" ] || { printf 'not a plain Python or JSON change:\n%s\n' "$other" >&2; exit 1; }
files=$(git diff --name-only "$BASE_COMMIT" HEAD -- vllm)
[ -n "$files" ] || { echo "nothing to change" >&2; exit 1; }

ctx=$(mktemp -d "${TMPDIR:-/tmp}/appliance-image.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
touch "$ctx/base.sha256" "$ctx/added.txt"
sum() { if command -v sha256sum >/dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1; }
while IFS= read -r f; do
  mkdir -p "$ctx/tree/$(dirname "$f")"
  git show "HEAD:$f" > "$ctx/tree/$f"
  if git cat-file -e "$BASE_COMMIT:$f" 2>/dev/null; then
    printf '%s  %s\n' "$(git show "$BASE_COMMIT:$f" | sum)" "$f" >> "$ctx/base.sha256"
  else
    printf '%s\n' "$f" >> "$ctx/added.txt"
  fi
  printf '%s  %s\n' "$(sum < "$ctx/tree/$f")" "$f" >> "$ctx/new.sha256"
done <<< "$files"
for f in patch-flashinfer.py prebuild-flashinfer.py; do git show "HEAD:appliance/$f" > "$ctx/$f"; done
# The context names its own base image and revision, so both build paths give the same image.
sed "s|^ARG BASE_IMAGE\$|ARG BASE_IMAGE=$BASE_IMAGE|" appliance/Dockerfile > "$ctx/Dockerfile"
grep -qxF "ARG BASE_IMAGE=$BASE_IMAGE" "$ctx/Dockerfile"
printf 'LABEL org.opencontainers.image.source=https://github.com/djalmajr/vllm org.opencontainers.image.revision=%s\n' \
  "$(git rev-parse HEAD)" >> "$ctx/Dockerfile"

if [ "${2:-}" = context-only ]; then
  COPYFILE_DISABLE=1 tar $(tar --version | grep -q bsdtar && echo --no-xattrs) -C "$ctx" -cf - .
  exit
fi
docker build --pull=false -t "$tag" "$ctx"
