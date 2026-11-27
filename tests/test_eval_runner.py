import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parents[1] / "evals" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_print_repeats_summarises_flaky_rows(capsys):
    m = _load()
    base = {"micro_precision": 1.0, "micro_recall": 1.0, "false_positive_rate": 0.0, "sent_to_human": 1}
    runs = [{**base, "row_pass_rate": 1.0, "failures": []},
            {**base, "row_pass_rate": 42 / 43, "failures": [{"row_id": "e08"}]}]
    m.print_repeats(runs)
    out = capsys.readouterr().out
    assert "rows that failed: e08 1/2" in out and "mean 98.8%" in out
