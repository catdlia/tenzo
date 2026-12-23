"""python -m tenzo.kv.plan: plans from measured tables, refusals, the size the engine reported, a full run on a tiny random model."""
import csv
import json
import types

import numpy as np
import pytest

from tenzo.kv import alloc, plan

RNG = np.random.default_rng(0)


def write(path, levels, layers=4):
    weight = {f"{k}{i}": w for (k, i), w in zip([(k, i) for k in "KV" for i in range(layers)], RNG.lognormal(0, 1.5, 2 * layers))}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(plan.FIELDS)
        for win in range(2):
            w.writerows(["ntrex", "x", f"{el}:{lv}", win, 100, weight[el] * 4.0 ** -j] for el in weight for j, lv in enumerate(levels))


def test_plan_from_tables(tmp_path):
    for x in ("ukr", "pol"):
        write(tmp_path / f"sens_ntrex_{x}.csv", alloc.MEASURED)
    plan.main(["--langs", "uk,pl", "--target", "sim", "--sens", str(tmp_path), "--out", str(tmp_path / "o")])
    p = json.loads((tmp_path / "o/plan.json").read_text())
    assert p["bits_per_element"] <= 5 and p["uniform"] == 16 and p["llama_cpp"] is None and len(p["K"]) == len(p["V"]) == 4
    assert sum(r["plan"] for r in p["predicted_kl"].values()) <= sum(r["uniform"] for r in p["predicted_kl"].values())


def test_says_when_a_plan_will_not_help(tmp_path, capsys):
    with open(tmp_path / "sens_ntrex_eng.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(plan.FIELDS)
        w.writerows(["ntrex", "x", f"{k}{i}:{lv}", 0, 100, 4.0 ** -j] for k in "KV" for i in range(4) for j, lv in enumerate(alloc.MEASURED))      # all layers alike
    plan.main(["--langs", "en", "--target", "sim", "--sens", str(tmp_path), "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert "will hardly help" in out and "English only" in out


def test_engine_plan_and_refusals(tmp_path):
    write(tmp_path / "engine_sens_ntrex_eng.csv", plan.ENGINE)
    args = ["--langs", "en", "--sens", str(tmp_path), "--out", str(tmp_path / "o")]
    plan.main(args)
    p = json.loads((tmp_path / "o/plan.json").read_text())
    rows = [x.split() for x in (tmp_path / "o/llama.plan").read_text().splitlines()]
    assert [r[0] for r in rows] == ["0", "1", "2", "3"] and {t for r in rows for t in r[1:]} <= set(plan.ENGINE)
    assert np.mean([plan.ENGINE[t] for r in rows for t in r[1:]]) == p["bits_per_element"] <= 5.5
    assert "LLAMA_KV_PLAN=" in p["llama_cpp"]
    with pytest.raises(SystemExit, match="4.5"):
        plan.main([*args, "--budget", "4"])
    with pytest.raises(SystemExit, match="no sensitivities"):
        plan.main(["--langs", "en", "--target", "sim", "--sens", str(tmp_path), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="--text"):
        plan.main(["--model", "m", "--out", str(tmp_path / "o")])


def test_size_equals_the_engine_log():
    """EuroLLM-1.7B, 512 cells: llama.cpp reported 48.00 MiB for f16 and 16.50 MiB for q5_0 (results/2026-12-22_fix/engine/check)."""
    c = types.SimpleNamespace(num_hidden_layers=24, num_key_value_heads=8, num_attention_heads=16, head_dim=128, hidden_size=2048)
    c.get_text_config = lambda: c
    assert plan.cache_mib(c, 16, 512) == 48 and plan.cache_mib(c, 5.5, 512) == 16.5


@pytest.mark.parametrize("target", ["llamacpp", "sim"])
def test_the_whole_command_on_a_tiny_model(tmp_path, target, capsys):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"<u>": 0, "<s>": 1, **{f"w{i}": i + 2 for i in range(190)}}, unk_token="<u>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tr.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", unk_token="<u>").save_pretrained(tmp_path / "m")
    torch.manual_seed(0)
    tr.AutoModelForCausalLM.from_config(tr.Qwen3Config(vocab_size=200, hidden_size=128, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                                                       max_position_embeddings=128)).save_pretrained(tmp_path / "m")
    for x in ("uk", "tr", "en"):
        (tmp_path / f"{x}.txt").write_text(" ".join(f"w{i}" for i in RNG.integers(0, 190, 200)))
    plan.main(["--model", str(tmp_path / "m"), *[y for x in ("uk", "tr", "en") for y in ("--text", f"{x}={tmp_path / x}.txt")], "--target", target, "--windows", "4", "--check", "2",
               "--length", "32", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert out.index("FORECAST") < out.index("PLAN:") < out.index("CHECK")
    p = json.loads((tmp_path / "o/plan.json").read_text())
    assert set(p["measured_kl"]) == {"uk", "tr", "en"} and all(r["windows"] == 2 and r["plan"] > 0 for r in p["measured_kl"].values())
    rows = list(csv.DictReader(open(tmp_path / f"o/sens_{target}.csv")))
    assert [next(r["lang"] for r in rows if r["window"] == str(w)) for w in range(4)] == ["uk", "tr", "en", "uk"]
    assert (tmp_path / "o/llama.plan").exists() == (target == "llamacpp")
    plan.main(["--sens", str(tmp_path / "o"), "--target", target, "--out", str(tmp_path / "o2")])                        # the file it writes is the file it reads
    again = json.loads((tmp_path / "o2/plan.json").read_text())
    assert (again["K"], again["V"]) == (p["K"], p["V"])


def test_windows_do_not_overlap(tmp_path):
    (tmp_path / "t.txt").write_text("x" * 25)
    tok = lambda s, add_special_tokens=True: {"input_ids": ([1] if add_special_tokens else []) + list(range(10, 10 + len(s)))}
    t = type("T", (), {"bos_token_id": 1, "__call__": lambda self, *a, **k: tok(*a, **k)})()
    w = plan.read_windows(t, tmp_path / "t.txt", 3, 8)
    assert [x[0] for x in w] == [1, 1, 1] and sum((x[1:] for x in w), []) == list(range(10, 31))
    with pytest.raises(SystemExit, match="tokens"):
        plan.read_windows(t, tmp_path / "t.txt", 4, 8)
