#!/bin/bash
set -eu
mkdir -p data
base=https://raw.githubusercontent.com/patronus-ai/financebench/cc39aeb4afdf33909ee1412188bf89035950c2eb
while read -r hash file; do
    if [[ "$file" == data/questions.jsonl ]]; then
        source=data/financebench_open_source.jsonl
    else
        source=pdfs/${file#data/}
    fi
    if ! echo "$hash  $file" | sha256sum --check --status; then
        curl --fail --location --retry 3 "$base/$source" -o "$file"
    fi
done < checksums
sha256sum --check checksums
