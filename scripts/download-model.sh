#!/bin/sh
# Downloads the FLUX.2 [klein] 4B checkpoint (about 16 GB) from Hugging Face.
# usage: scripts/download-model.sh [DIR]
set -e

dir=${1:-models/FLUX.2-klein-4B}
url=https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main

for f in \
    text_encoder/config.json \
    text_encoder/model.safetensors.index.json \
    text_encoder/model-00001-of-00002.safetensors \
    text_encoder/model-00002-of-00002.safetensors \
    tokenizer/vocab.json \
    tokenizer/merges.txt \
    tokenizer/added_tokens.json \
    transformer/config.json \
    transformer/diffusion_pytorch_model.safetensors \
    vae/diffusion_pytorch_model.safetensors
do
    if [ -f "$dir/$f" ]; then
        echo "have $f"
        continue
    fi
    echo "get  $f"
    mkdir -p "$(dirname "$dir/$f")"
    # partial downloads keep the .part suffix and are resumed on the next run
    curl -fL --retry 5 -C - -o "$dir/$f.part" "$url/$f"
    mv "$dir/$f.part" "$dir/$f"
done
echo "done: $dir"
