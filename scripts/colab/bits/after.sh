#!/bin/bash
# Waits until a session is gone (only one GPU session is possible), then allocates the next one.
#   after.sh <old session> <alloc.sh arguments...>
cd "$(dirname "$0")/../../.." || exit 3
old=$1; shift
until o=$(timeout 60 colab sessions </dev/null 2>&1) && ! echo "$o" | grep -qF "[$old]"; do sleep 300; done
echo "$(date +%T) $old is gone"
exec scripts/colab/bits/alloc.sh "$@"
