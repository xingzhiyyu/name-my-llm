#!/bin/bash
set -eu
session=ntl-mark-l4
colab status -s "$session" | grep -F "[$session] gpu-l4-s-ase1b1-1bnkf3c24a4cp"
key=${COLAB_KEY:-/tmp/ntl_mark_key}
if [[ ! -f "$key" ]]; then ssh-keygen -q -t ed25519 -N '' -f "$key"; fi
scp -i "$key" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$key.hosts" -o "ProxyCommand=colab ssh --proxy-mode -s $session -i $key" "$@"
