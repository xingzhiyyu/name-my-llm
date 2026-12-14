#!/bin/bash
set -eu
session=ntl-llama-depth-a100
colab status -s "$session" | grep -F "[$session] gpu-a100-s-usc1c0-ia5lb51k4uqi"
key=${COLAB_KEY:-/tmp/ntl_llama_depth_key}
if [[ ! -f "$key" ]]; then ssh-keygen -q -t ed25519 -N '' -f "$key"; fi
scp -i "$key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$key.hosts" -o "ProxyCommand=colab ssh --proxy-mode -s $session -i $key" "$@"
