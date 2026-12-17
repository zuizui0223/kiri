#!/bin/bash
set -eu
mkdir -p input
while read -r id digest; do
  f="input/$id.zip"
  if [ ! -f "$f" ]; then
    gh api "repos/zuizui0223/kiri/actions/artifacts/$id/zip" > "$f.tmp"
    mv "$f.tmp" "$f"
  fi
  echo "$digest  $f" | sha256sum -c -
  unzip -oq "$f" -d "input/$id"
done < inputs.txt
