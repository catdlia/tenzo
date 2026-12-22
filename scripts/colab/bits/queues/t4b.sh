# order core_2: rotations 1 and 2 are correlated (0.17), so the rest of t4b is replaced by --rot-pre 1 at commit 398717a
git clone -q --filter=blob:none https://github.com/catdlia/tenzo.git /content/tenzo_rp; git -C /content/tenzo_rp checkout -q 398717a9d1b413dd4f579c3463d8446bd053f818 || exit 1
TENZO=/content/tenzo_rp bash /content/queues/rp.sh
