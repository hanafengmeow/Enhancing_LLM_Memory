"""The real experiment files of the tune step (bipo/config/experiments/tune_*.yaml): each loads, names its own train run
and tag, and no two test files name one setting."""

import bipo.tune.pipeline as pipeline


def test_every_tune_file_names_its_train_run_and_the_test_files_name_the_chosen_settings():
    runs = {"rewritten_L24": "rewritten-wb-L24", "verbatim_L24": "verbatim-L24", "rewritten_L52": "rewritten-L52",
            "verbatim_L52": "verbatim-L52", "rewritten_L32": "rewritten-L32", "rewritten_L16": "rewritten-L16",
            "rewritten_L40": "rewritten-L40", "verbatim_L32": "verbatim-L32", "verbatim_L40": "verbatim-L40", "verbatim_L36": "verbatim-L36",
            "verbatim_L44": "verbatim-L44", "verbatim_L48": "verbatim-L48"}  # one tune file per trained vector, each naming its own train run and tag
    later = {f"verbatim_L{n}": f"verbatim-L{n}" for n in (8, 16, 20, 22, 26, 28, 56, 60)}  # trained 2026-11-14 (user: around 24, shallower, deeper)
    for name, run in {**runs, **later}.items():
        exp = pipeline.load_experiment(f"tune_{name}.yaml")
        assert exp["multipliers"] == [0.5, 1, 2] and exp["epochs"] == ["best", 10, 20] and exp["groups"] is None
        assert exp["part"] == "tune" and exp["papers"] == "pairs_tune_v3.jsonl" and exp["n_random"] == 4
        assert exp["split"] == "split_v3.csv"
        assert exp["train_run"] == f"train/2026-11-{14 if name in later else 13}_qwen3-32b_{run}" and exp["tag"] == name.replace("_", "-")
    chosen = {"verbatim_L24": 1, "rewritten_L24": 1, "verbatim_L32": 1, "verbatim_L32_m05": 0.5, "verbatim_L36": 1, "verbatim_L40": 1,
              "verbatim_L48_m05": 0.5, "rewritten_L16_m2": 2, "rewritten_L32_m2": 2, "rewritten_L40_m05": 0.5, "rewritten_L52": 1,
              "verbatim_L22": 1, "verbatim_L22_m2": 2}
    named = set()                               # the test part: the settings chosen on tune (designdoc.md), each the last epoch
    for name, strength in chosen.items():       # at one strength with 20 controls, no setting named by two files
        exp = pipeline.load_experiment(f"tune_test_{name}.yaml")
        assert (exp["part"], exp["epochs"], exp["multipliers"], exp["n_random"]) == ("test", [20], [strength], 20)
        assert (exp["papers"], exp["split"]) == ("pairs_test_v3.jsonl", "split_v3.csv") and exp["groups"] is None
        assert exp["tag"] == f"test-{name}".replace("_", "-") and (exp["train_run"], strength) not in named
        key = "_".join(name.split("_")[:2])          # the tune file of the same vector names the same train run
        assert exp["train_run"] == f"train/2026-11-{14 if key in later else 13}_qwen3-32b_" + {**runs, **later}[key]
        named.add((exp["train_run"], strength))


def test_the_all_build_files_name_their_own_runs_and_every_build_group():
    """all_build/ (user, 2026-11-17): the verbatim layer-24 vector trained on every build paper, its tune run and its one
    test setting; each loaded through the sub-folder path, each naming a run of its own (all-..., test-all-...)."""
    import bipo.train.pipeline as train
    tr = train.load_experiment("all_build/train_verbatim_all.yaml")
    known = train.load_experiment("train_verbatim.yaml")
    assert tr["groups"] == tr["eval_groups"] == ["known", "notsure", "recalled"] and tr["tag"] == "all-verbatim"
    assert {k: v for k, v in tr.items() if k not in ("groups", "eval_groups", "tag", "file", "description")} == \
        {k: v for k, v in known.items() if k not in ("groups", "eval_groups", "tag", "file", "description")}
    run = "train/2026-11-17_qwen3-32b_all-verbatim-L24"
    tune = pipeline.load_experiment("all_build/tune_verbatim_all_L24.yaml")
    assert (tune["part"], tune["train_run"], tune["tag"], tune["epochs"], tune["multipliers"]) == \
        ("tune", run, "all-verbatim-L24", ["best", 10, 20], [0.5, 1, 2])
    test = pipeline.load_experiment("all_build/tune_test_verbatim_all_L24.yaml")
    assert (test["part"], test["train_run"], test["tag"], test["epochs"], test["multipliers"], test["n_random"]) == \
        ("test", run, "test-all-verbatim-L24", [20], [1], 20)
