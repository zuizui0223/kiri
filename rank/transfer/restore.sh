#!/bin/bash
set -eu
while read -r id hash; do
 if [ ! -f "$id.zip" ]; then
    gh api "repos/zuizui0223/kiri/actions/artifacts/$id/zip" > "$id.tmp"
    mv "$id.tmp" "$id.zip"
 fi
 echo "$hash  $id.zip" | sha256sum -c -
 unzip -oq "$id.zip"
done < inputs.txt
