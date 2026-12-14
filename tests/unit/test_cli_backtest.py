import pandas as pd
import pytest
from helpers import DEFAULT_CONFIG, FAST_OVERRIDES, REPO_ROOT, fast_settings

from credit_decisions import cli
from credit_decisions.backtest import rolling_origin_backtest
from credit_decisions.config import Settings
from credit_decisions.data import load_dataset
from credit_decisions.modeling import CandidateSpec
from credit_decisions.synthetic import make_applicants, make_loans


def _fast_args() -> list[str]:
    args = []
    for key in ("data.expected_sha256", "data.minimum_rows", "evaluation.bootstrap_resamples",
                "evaluation.permutation_sample_size", "evaluation.permutation_repeats",
                "governance.min_segment_size"):
        value = FAST_OVERRIDES[key]
        args += ["--set", f"{key}={'null' if value is None else value}"]
    args += ["--set", "models.candidates={logistic_regression: {C: [1.0]}}",
             "--set", "evaluation.backtest_origins=[2015-10]"]
    return args


def test_backtest_trains_per_origin_with_observable_outcomes(synthetic_csv):
    s = fast_settings()
    frame, _ = load_dataset(synthetic_csv, s)
    table = rolling_origin_backtest(frame, s, CandidateSpec("logistic_regression", {"C": 1.0}),
                                    ["2013-10", "2015-10", "2017-10", "2007-07"], 3)
    # 2017-10 is beyond the maturity cutoff and 2007-07 has no history: both skipped
    assert table["origin"].tolist() == ["2013-10", "2015-10"]
    for _, row in table.iterrows():
        dev_end = pd.Timestamp(row["development_window"].split(" to ")[1])
        origin = pd.Timestamp(row["origin"])
        assert (origin.year - dev_end.year) * 12 + origin.month - dev_end.month - 1 >= 36
    assert table["roc_auc"].between(0.5, 1).all()


def test_missing_config_returns_error_code(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDIT_DECISIONS_CONFIG", raising=False)
    assert cli.main(["validate"]) == 2
    assert "Configuration file not found" in caplog.text


def test_missing_data_file_is_an_error_not_a_download(tmp_path, caplog):
    code = cli.main(["train", "--config", str(DEFAULT_CONFIG), "--data",
                     str(tmp_path / "absent.csv")])
    assert code == 2
    assert "Data file not found" in caplog.text


def test_validate_command_prints_quality_report(synthetic_csv, capsys):
    code = cli.main(["validate", "--config", str(DEFAULT_CONFIG), "--data", str(synthetic_csv),
                     *_fast_args()])
    assert code == 0
    assert '"target_rate"' in capsys.readouterr().out


def test_legacy_invocation_without_subcommand_downloads_only(synthetic_csv, capsys):
    code = cli.main(["--config", str(DEFAULT_CONFIG), "--data", str(synthetic_csv),
                     "--download-only"])
    assert code == 0
    assert "Dataset available" in capsys.readouterr().out


def test_download_command_uses_configured_url(monkeypatch, tmp_path, capsys):
    calls = {}

    def fake_download(url, target, sha, overwrite=False):
        calls.update(url=url, target=target, sha=sha, overwrite=overwrite)
        return target

    monkeypatch.setattr(cli, "download_dataset", fake_download)
    assert cli.main(["download", "--config", str(DEFAULT_CONFIG), "--data",
                     str(tmp_path / "d.csv"), "--force"]) == 0
    assert calls["url"].startswith("https://zenodo.org/records/11295916")
    assert calls["sha"] == Settings.load(DEFAULT_CONFIG).data.expected_sha256
    assert calls["overwrite"] is True


def test_train_then_score_commands(synthetic_csv, tmp_path, capsys):
    reports, models = tmp_path / "reports", tmp_path / "models"
    code = cli.main(["train", "--config", str(DEFAULT_CONFIG), "--data", str(synthetic_csv),
                     "--output", str(reports), "--model-dir", str(models), *_fast_args()])
    assert code == 0
    out = capsys.readouterr().out
    assert "Selected model: logistic_regression" in out
    assert "Test decisions" in out
    apps = tmp_path / "apps.csv"
    make_applicants(n=8).to_csv(apps, index=False)
    scored_path = tmp_path / "scored.csv"
    assert cli.main(["score", "--model", str(models), "--input", str(apps), "--output",
                     str(scored_path)]) == 0
    scored = pd.read_csv(scored_path)
    assert len(scored) == 8
    assert "reason_1" in scored.columns
    assert cli.main(["score", "--model", str(models), "--input", str(apps), "--no-reasons",
                     "--no-capacity"]) == 0
    assert "application_id" in capsys.readouterr().out


def test_demo_command_runs_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO_ROOT)
    out = tmp_path / "demo"
    code = cli.main(["demo", "--output", str(out), "--rows", "8000",
                     "--set", "models.candidates={logistic_regression: {C: [1.0]}}",
                     "--set", "evaluation.bootstrap_resamples=20",
                     "--set", "evaluation.backtest_origins=[2015-10]"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Synthetic data only" in printed
    assert "APP-00001" in printed
    assert (out / "scored_applicants.csv").exists()
    assert (out / "reports" / "report.md").exists()


def test_synthetic_generator_matches_source_schema():
    loans = make_loans(n=200, seed=1)
    assert list(loans.columns) == ["id", "issue_d", "revenue", "dti_n", "loan_amnt", "fico_n",
                                   "experience_c", "emp_length", "purpose", "home_ownership_n",
                                   "addr_state", "zip_code", "Default", "title", "desc"]
    assert loans["id"].is_unique
    assert set(loans["Default"]) <= {0, 1}
    pd.testing.assert_frame_equal(loans, make_loans(n=200, seed=1))


@pytest.mark.parametrize("command", [["--version"], ["--help"]])
def test_version_and_help_exit_cleanly(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(command)
    assert exc.value.code == 0
