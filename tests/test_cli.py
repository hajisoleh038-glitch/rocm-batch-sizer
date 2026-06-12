import json

from rocm_batch_sizer.cli import main


def test_cli_json(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert main(["examples/models.csv", "--json", str(out)]) == 0
    assert "ROCm Batch Sizer Report" in capsys.readouterr().out
    assert json.loads(out.read_text())["model_count"] == 4
