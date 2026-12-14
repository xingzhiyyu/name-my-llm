#!/bin/bash
set -eu
session=ntl-q8-a100
colab status -s "$session" | grep -F "[$session] gpu-a100-s-usc1f0-3phonpod202eu"
key=${COLAB_KEY:-/tmp/ntl_depth_key}
if [[ ! -f "$key" ]]; then ssh-keygen -q -t ed25519 -N '' -f "$key"; fi
scp -i "$key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$key.hosts" -o "ProxyCommand=colab ssh --proxy-mode -s $session -i $key" "$@"
