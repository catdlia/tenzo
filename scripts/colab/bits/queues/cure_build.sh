# order long_7: the patched engine, built on the CPU while the card works; cure() waits for this script by its name
. /content/queues/lib.sh
at $LC tenzo_cure || exit 9
nice -n 10 python scripts/long_engine.py --plan-engine --work /content/w --out /content/cure --stage build; echo "CUREBUILD rc=$? $(date +%T)"
