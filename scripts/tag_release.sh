#!/usr/bin/env bash
# Create and push a signed tag for a release on the develop commit merged into origin/main.
# Usage: scripts/tag_release.sh <version>   e.g. scripts/tag_release.sh v1.4.2
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <version>" >&2
    exit 1
fi

version="$1"
if ! [[ ${version} =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "invalid version: ${version} (expected vX.Y.Z)" >&2
    exit 1
fi

git fetch origin main --tags

if git rev-parse -q --verify "refs/tags/${version}" >/dev/null; then
    echo "tag ${version} already exists locally. Delete it first: git tag -d ${version}" >&2
    exit 1
fi
if git ls-remote --exit-code --tags origin "refs/tags/${version}" >/dev/null 2>&1; then
    echo "tag ${version} already exists on origin" >&2
    exit 1
fi

# origin/main is a merge commit of develop. Tag the merged develop commit (the second parent)
# so that the tag is reachable from develop.
if ! target="$(git rev-parse -q --verify origin/main^2)"; then
    echo "origin/main is not a merge commit. Is the develop to main pull request merged with a merge commit?" >&2
    exit 1
fi

# the version in every file on the merged develop commit must match the requested version (the files have no "v")
expected="${version#v}"
declare -A version_sed=(
    ["perception_eval/package.xml"]='s|.*<version>\(.*\)</version>.*|\1|p'
    ["pyproject.toml"]='s|^version = "\(.*\)"$|\1|p'
    ["setup.cfg"]='s|^version = \(.*\)$|\1|p'
)
for file in perception_eval/package.xml pyproject.toml setup.cfg; do
    file_version="$(git show "${target}:${file}" | sed -n "${version_sed[${file}]}" | head -n 1)"
    if [ "${file_version}" != "${expected}" ]; then
        echo "${file} version is '${file_version}' on the second parent of origin/main, expected ${expected}. Is the release PR merged?" >&2
        exit 1
    fi
done

echo "Tag ${version} will be created on the develop commit merged into origin/main:"
git log -1 --oneline "${target}"
read -r -p "Continue? [y/N] " answer
if [ "${answer}" != "y" ]; then
    echo "aborted"
    exit 1
fi

git tag -s "${version}" "${target}" -m "${version}"
git push origin "refs/tags/${version}:refs/tags/${version}"
