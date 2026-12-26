# D-A19 verdict-rot (rotations 1 and 2)

Code `scripts/bits_da18_da19.py` at f1e8c442 (ds). Data on branch `claude/2026-12-19-colab` at 55dc60b9:
rotation 0 = `results/2026-12-22_req/core_da18/<model>/` (same A100 session), rotations 1 and 2 =
`results/2026-12-22_req/core_da19/<model>/rot<k>/`.

9B pair:
```
R=data/results/2026-12-22_req
# manifest_9b.json:
# {"pair":"9b","models":{
#   "mamaylm-9b":{"lang":"ukr","dirs":{"0":"$R/core_da18/mamaylm-9b","1":"$R/core_da19/mamaylm-9b/rot1","2":"$R/core_da19/mamaylm-9b/rot2"}},
#   "bggpt-9b":{"lang":"bul","dirs":{"0":"$R/core_da18/bggpt-9b","1":"$R/core_da19/bggpt-9b/rot1","2":"$R/core_da19/bggpt-9b/rot2"}}}}
python -B code/scripts/bits_da18_da19.py verdict-rot --manifest manifest_9b.json --pair 9b --out verdict_rot_9b.json
```
Opened once, 26.12. The 7B pair is opened when its rotations are in.
