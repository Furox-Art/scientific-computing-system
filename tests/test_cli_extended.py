"""Extended tests for the CLI to achieve high coverage.

Drives :func:`cds.cli.main` with an explicit ``argv`` and captures output via
``capsys``. The ``calc`` subcommand reads interactive prompts through
:func:`builtins.input`, which tests monkeypatch to feed scripted answers —
the previous approach patched ``typer.prompt`` instead.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cds.cli import EXIT_ERROR, EXIT_OK, main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["version"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "version" in out.lower()


def test_cli_info(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["info"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "System" in out
    assert "Architecture" in out


def test_cli_modules(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["modules"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Scientific Modules" in out
    assert "cds.quantum" in out


def test_cli_constants(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["constants"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Physical Constants" in out
    assert "c" in out


def test_cli_hypothesize_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["hypothesis", "Test question", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Dry run mode" in out


def test_cli_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["prompt", "How to fix gravity?"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "How to fix gravity?" in out


def test_cli_hypothesize_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output_file = tmp_path / "hypo.json"
    rc = main(["hypothesis", "Test", "--num", "1", "--output", str(output_file)])
    capsys.readouterr()
    assert rc == 0
    assert output_file.exists()

    with open(output_file) as f:
        data = json.load(f)
        assert len(data) == 1
        assert "statement" in data[0]


def test_cli_calc_ke(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # Mock user input for mass and velocity
    inputs = iter(["10", "5"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    rc = main(["calc", "ke"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Kinetic Energy = 125.0000 J" in out


def test_cli_benchmark(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["benchmark"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Benchmarking System" in out


def test_cli_hypothesis_basic(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["hypothesis", "Why is the sky blue?"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Generating hypotheses for" in out
    assert "H-" in out  # Table row contains H-ID


def test_cli_calc_gravity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = iter(["5.97e24", "7.35e22", "3.84e8"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    rc = main(["calc", "gravity"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Force =" in out


def test_cli_calc_wave(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("builtins.input", lambda _: "500e-9")
    rc = main(["calc", "wave"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Frequency =" in out


def test_cli_calc_gas(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    inputs = iter(["1", "300", "0.024"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    rc = main(["calc", "gas"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Pressure =" in out


def test_cli_calc_invalid(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["calc", "unknown"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Unknown formula" in out


def test_cli_hypothesis_zero_num_omits_detail_panel(capsys: pytest.CaptureFixture[str]) -> None:
    # --num 0 makes generate() return an empty list, so the `if hypos:` guard
    # is False and the "Detailed view of first hypothesis" line is skipped.
    # The command still succeeds and prints the (empty) table title.
    rc = main(["hypothesis", "anything", "--num", "0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Detailed view" not in out


def test_cli_stats(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["stats", "1,2,3,4,5"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mean" in out
    assert "3" in out


def test_cli_sample_gaussian(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["sample", "gaussian", "-n", "3", "--seed", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(out.strip().split(",")) == 3


def test_cli_sample_invalid(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["sample", "uniform", "-n", "2", "--a", "1", "--b", "0"])
    assert rc == 1


def test_cli_stats_invalid(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["stats", "1,x,3"])
    assert rc == 1


def test_cli_stats_single(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["stats", "5"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mean" in out
    assert "stdev" not in out  # n==1 skips stdev rows


def test_cli_sample_all_dists(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    for dist in ("uniform", "exponential", "poisson"):
        rc = main(["sample", dist, "-n", "2", "--seed", "0"])
        assert rc == 0
        assert capsys.readouterr().out.strip()


def test_cli_plot_file_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--kind acf with too-short series surfaces ValueError."""
    import cds.plot as plot_mod

    def boom(*_a: object, **_k: object) -> object:
        raise ValueError("data must have at least 2 observations")

    monkeypatch.setattr(plot_mod, "plot_acf", boom)
    path = tmp_path / "x.png"
    rc = main(["plot", "1", "--kind", "acf", "--file", str(path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Error" in out


def test_cli_integrate(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["integrate", "x2", "--a", "0", "--b", "1", "-n", "100"])
    out = capsys.readouterr().out
    assert rc == 0
    result = float(out.split("≈", 1)[1].split()[0])
    assert result == pytest.approx(1.0 / 3.0, rel=1e-9)


def test_cli_integrate_trap(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["integrate", "unit", "--a", "0", "--b", "2", "--method", "trap", "-n", "10"])
    assert rc == 0
    out = capsys.readouterr().out
    result = float(out.split("≈", 1)[1].split()[0])
    assert result == pytest.approx(2.0, rel=1e-12)


def test_cli_integrate_bad_n(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    rc = main(["integrate", "sin", "-n", "0"])
    assert rc == 1


@pytest.mark.parametrize(
    ("method", "expected"), [("trap", 5.30280570117984e307), ("simpson", 5.196775833934615e307)]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_cli_integrate_large_finite_exp(
    method: str, expected: float, reverse: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = ("709", "708") if reverse else ("708", "709")
    rc = main(["integrate", "exp", "--a", a, "--b", b, "--method", method, "-n", "2"])
    captured = capsys.readouterr()
    assert rc == EXIT_OK
    result = float(captured.out.split("≈", 1)[1].split()[0])
    assert math.isfinite(result)
    # The CLI prints ten significant digits, not the full float precision.
    assert result == pytest.approx(-expected if reverse else expected, rel=1e-9)
    assert captured.err == ""


@pytest.mark.parametrize("method", ["trap", "simpson"])
@pytest.mark.parametrize("bound", ["a", "b"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_cli_integrate_rejects_nonfinite_bounds_before_evaluation(
    method: str,
    bound: str,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = 0

    def integrand(x: float) -> float:
        nonlocal calls
        calls += 1
        return 1.0

    monkeypatch.setattr(math, "exp", integrand)
    rc = main(["integrate", "exp", f"--{bound}={value}", "--method", method, "-n", "2"])
    captured = capsys.readouterr()
    assert rc == EXIT_ERROR
    assert "Error" in captured.out
    assert "finite" in captured.out
    assert "≈" not in captured.out
    assert captured.err == ""
    assert calls == 0


@pytest.mark.parametrize("method", ["trap", "simpson"])
@pytest.mark.parametrize("b", ["2e200", "1e200"])
def test_cli_integrate_rejects_nonfinite_result(
    method: str, b: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # x*x overflows to inf; a zero interval produces nan rather than inf.
    rc = main(["integrate", "x2", "--a", "1e200", "--b", b, "--method", method, "-n", "2"])
    captured = capsys.readouterr()
    assert rc == EXIT_ERROR
    assert "Error" in captured.out
    assert "finite" in captured.out
    assert "≈" not in captured.out
    assert captured.err == ""


@pytest.mark.parametrize("method", ["trap", "simpson"])
def test_cli_integrate_reports_real_overflow(
    method: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # math.exp(710) raises a real OverflowError; do not mock the exception.
    rc = main(["integrate", "exp", "--a", "709", "--b", "710", "--method", method, "-n", "2"])
    captured = capsys.readouterr()
    assert rc == EXIT_ERROR
    assert "Error" in captured.out
    assert "≈" not in captured.out
    assert "Traceback" not in captured.out + captured.err
    assert captured.err == ""
