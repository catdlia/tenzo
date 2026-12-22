cd /content/tenzo
git checkout 7639d9c9cbe2721ac7723c3b6299deff3771729a
export PYTHONPATH=python HF_HOME=/content/hf OUT=/content/bits
python scripts/bits_measure.py --model llama-3.2-3b --langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq --out /content/compat
echo "rc=$? compat" > /content/bits_markers/compat.done
