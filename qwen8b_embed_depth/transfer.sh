#!/bin/bash
set -eu
session=ntl-q8embed-a100
colab status -s "$session" | grep -F "[$session] gpu-a100-s-ass1c0-1k59cetv9psny"
key=${COLAB_KEY:-/tmp/ntl_q8embed_a100_key}
if [[ ! -f "$key" ]]; then ssh-keygen -q -t ed25519 -N '' -f "$key"; fi
scp -i "$key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$key.hosts" -o "ProxyCommand=colab ssh --proxy-mode -s $session -i $key" "$@"
