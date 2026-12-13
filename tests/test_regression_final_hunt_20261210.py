"""Final-hunt regressions: verdict integrity, CLI cleanliness, numeric scale safety."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cds.validation import ValidationCheck, ValidationReport


def test_validation_check_rejects_unknown_status_values() -> None:
    from cds.validation.report import CheckStatus

    # Plain strings for valid statuses are coerced to the enum (the old
    # identity-check fail-open); anything else is refused.
    coerced = ValidationCheck(name="x", status="fail", message="boom")  # type: ignore[arg-type]
    assert coerced.status is CheckStatus.FAIL
    with pytest.raises(ValueError):
        ValidationCheck(name="x", status="boom", message="boom")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ValidationCheck(name="x", status=12345, message="boom")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ValidationCheck(name="x", status=True, message="boom")  # type: ignore[arg-type]
    ok = ValidationCheck(name="x", status="pass", message="fine")  # type: ignore[arg-type]
    assert ok.status is CheckStatus.PASS


def test_validation_report_passed_is_not_fooled_by_string_fail() -> None:
    from cds.validation.report import CheckStatus

    rep = ValidationReport(checks=[ValidationCheck(name="c", status=CheckStatus.FAIL, message="m")])
    assert rep.passed is False
    assert len(rep.failures) == 1


def test_gate_blocks_string_status_fail() -> None:
    from cds.validation import ValidationReport
    from cds.workflow.gates import GatePolicy, GateStatus, evaluate_research_gate
    from cds.workflow.types import AnalysisPlan, AnalysisRequest, PlanStep, Recommendation

    rep = ValidationReport(
        checks=[ValidationCheck(name="required-check", status="fail", message="boom")]  # type: ignore[arg-type]
    )
    plan = AnalysisPlan(
        request=AnalysisRequest(question="q?"),
        steps=(PlanStep(id="s1", description="d", method="m", rationale="r"),),
        recommendation=Recommendation(recommended="m", rationale="r", alternatives=("alt",)),
    )
    decision = evaluate_research_gate(
        plan, (rep,), policy=GatePolicy(required_checks=("required-check",))
    )
    assert decision.status is GateStatus.BLOCKED


def test_load_checkpoint_rejects_duplicate_keys(tmp_path: Path) -> None:
    from cds.provenance.manifest import RunManifest, load_checkpoint, save_checkpoint

    manifest = RunManifest(
        question="real question",
        run_id="run-1",
        created_utc="2026-01-01T00:00:00+00:00",
        environment={"python": "3.12"},
        data_hashes={"a": "0" * 64},
    )
    dest = tmp_path / "cp.json"
    save_checkpoint(dest, manifest, {"verdict": "READY"})
    text = dest.read_text(encoding="utf-8")
    forged = text.replace(
        '"question": "real question"', '"question": "FORGED", "question": "real question"'
    )
    assert forged != text
    dest.write_text(forged, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_checkpoint(dest)


def test_load_checkpoint_deep_json_is_value_error(tmp_path: Path) -> None:
    from cds.provenance.manifest import load_checkpoint

    dest = tmp_path / "deep.json"
    dest.write_text("[" * 50000 + "]" * 50000, encoding="utf-8")
    with pytest.raises(ValueError):
        load_checkpoint(dest)


def test_check_finite_huge_int_fails_instead_of_overflow() -> None:
    from cds.validation.checks import check_bounds, check_finite, check_positive
    from cds.validation.report import CheckStatus

    assert check_finite([10**400]).status is CheckStatus.FAIL
    assert check_positive([10**400]).status is CheckStatus.FAIL
    assert check_bounds([10**400], [(0, 1)]).status is CheckStatus.FAIL


def test_cli_stats_nan_and_huge_are_clean_errors(capsys: pytest.CaptureFixture[str]) -> None:
    from argparse import Namespace

    from cds.cli._exit_codes import EXIT_ERROR
    from cds.cli._handlers import _cmd_stats

    assert _cmd_stats(Namespace(values="nan,1")) == EXIT_ERROR
    assert _cmd_stats(Namespace(values="1e308,-1e308")) == EXIT_ERROR


def test_cli_hypothesis_output_failure_is_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from cds.cli._exit_codes import EXIT_ERROR
    from cds.cli._handlers import _cmd_hypothesis
    from cds.core.models import Domain

    args = Namespace(
        question="q?",
        domain=Domain.PHYSICS.value,
        num=1,
        show_prompt=False,
        dry_run=False,
        output=str(tmp_path / "missing-dir" / "out.json"),
    )
    assert _cmd_hypothesis(args) == EXIT_ERROR


def test_knowledge_graph_from_dict_validates_endpoints_and_duplicates() -> None:
    from cds.knowledge.graph import KnowledgeGraph

    concept = {"name": "A", "description": "a", "tags": [], "metadata": {}}
    bad_relation: dict[str, object] = {
        "name": "g",
        "concepts": [concept],
        "relations": [{"source": "ZZZ", "target": "A", "kind": "rel", "weight": 1.0}],
    }
    with pytest.raises(ValueError, match="unknown concept"):
        KnowledgeGraph.from_dict(bad_relation)
    dup: dict[str, object] = {
        "name": "g",
        "concepts": [concept, {**concept, "description": "b"}],
        "relations": [],
    }
    with pytest.raises(ValueError, match="Duplicate concept"):
        KnowledgeGraph.from_dict(dup)
    with pytest.raises(ValueError):
        KnowledgeGraph.from_dict(5)  # type: ignore[arg-type]


def test_knowledge_graph_save_surrogate_name_preserves_existing_file(tmp_path: Path) -> None:
    from cds.knowledge.graph import Concept, KnowledgeGraph

    dest = tmp_path / "graph.json"
    dest.write_text('{"good": true}', encoding="utf-8")
    graph = KnowledgeGraph(name="g")
    graph.concepts["\ud800bad"] = Concept(name="\ud800bad", description="x", tags=[])
    with pytest.raises(UnicodeEncodeError):
        graph.save(dest)
    assert dest.read_text(encoding="utf-8") == '{"good": true}'


def test_bpe_load_rejects_bad_vocab_and_eow(tmp_path: Path) -> None:
    from cds.nlp.bpe import BPETokenizer

    with pytest.raises(ValueError):
        BPETokenizer(vocab={"a": "x"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        BPETokenizer(vocab={"a": 0}, eow=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BPETokenizer(vocab={"a": 0, "b": 0})
    bad = tmp_path / "tok.json"
    bad.write_text(json.dumps({"vocab": {"a": 0}, "merges": [], "eow": 123}), encoding="utf-8")
    with pytest.raises(ValueError):
        BPETokenizer.load(bad)


def test_roc_auc_rejects_multiclass_and_nan_scores() -> None:
    from cds.ml.metrics import roc_auc

    with pytest.raises(ValueError):
        roc_auc([0, 1, 2], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        roc_auc([0, 1, 1], [float("nan"), 0.5, 0.6])


def test_knn_tie_breaks_by_first_seen_label() -> None:
    from cds.ml.neighbors import KNeighborsClassifier

    clf = KNeighborsClassifier(k=4)
    clf.fit([[0.0], [10.0], [11.0], [20.0]], ["A", "B", "B", "A"])
    assert clf.predict([5.0]) == "A"


def test_correlation_extreme_scales() -> None:
    from cds.stats.descriptive import correlation, spearman_correlation

    assert correlation([1e200, 2e200, 3e200], [1e200, 2e200, 3e200]) == pytest.approx(1.0)
    assert correlation([0.0, 1e-8], [0.0, 1e-8]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        spearman_correlation([float("nan"), 1, 2], [1, 2, 3])


def test_gaussian_nb_extreme_query_is_finite() -> None:
    from cds.ml.naive_bayes import GaussianNaiveBayes

    clf = GaussianNaiveBayes()
    clf.fit([[0.0], [10.0]], [0, 1])
    probs = clf.predict_proba([1e200])
    assert all(math.isfinite(p) for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0)


def test_negative_binomial_pmf_large_counts() -> None:
    from cds.probability.extra_distributions import negative_binomial_pmf

    value = negative_binomial_pmf(2000, 2000, 0.5)
    assert value == pytest.approx(0.006307437077907591, rel=1e-9)
    with pytest.raises(TypeError):
        negative_binomial_pmf(True, 2, 0.5)


def test_uniform_cdf_pdf_extreme_width() -> None:
    from cds.probability.distributions import uniform_cdf, uniform_pdf

    assert uniform_cdf(0.0, -1e308, 1e308) == pytest.approx(0.5)
    assert uniform_pdf(0.0, -1e308, 1e308) == pytest.approx(5e-309, rel=1e-6)
    assert uniform_cdf(1.0, 0.0, 1e-18) == pytest.approx(1.0)


def test_exponential_cdf_tiny_rate() -> None:
    from cds.probability.distributions import exponential_cdf

    assert exponential_cdf(1.0, lam=1e-18) == pytest.approx(1e-18, rel=1e-6)


def test_physics_formulas_extreme_scales() -> None:
    from cds.scientific.formulas import (
        coulomb_force,
        de_broglie_wavelength,
        gravitational_force,
        kinetic_energy,
    )

    assert kinetic_energy(1e-308, 1e200) == pytest.approx(5e91, rel=1e-9)
    assert gravitational_force(1e308, 1e308, 1e308) == pytest.approx(6.67430e-11, rel=1e-4)
    assert coulomb_force(1e200, 1e200, 1e200) == pytest.approx(8.9875517923e9, rel=1e-6)
    assert de_broglie_wavelength(1e-162, 1e-162) == pytest.approx(6.62607015e290, rel=1e-6)


def test_group_by_mean_unknown_column_raises() -> None:
    from cds.data_analysis.dataset import DataSet

    table = DataSet([{"g": "a", "y": 1.0}, {"g": "a", "y": 3.0}])
    with pytest.raises(ValueError):
        table.group_by("g").mean("yok")


def test_data_profile_rejects_bool_and_nan_counts() -> None:
    from cds.validation.adequacy import DataProfile

    with pytest.raises((TypeError, ValueError)):
        DataProfile(observations=True)
    with pytest.raises((TypeError, ValueError)):
        DataProfile(observations=float("nan"))  # type: ignore[arg-type]


def test_tree_rejects_nan_features() -> None:
    from cds.ml.tree import DecisionTreeClassifier

    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit([[float("nan")], [1.0]], [0, 1])


def test_kpss_lags_validation() -> None:
    from cds.stats.time_series import kpss_statistic

    with pytest.raises(ValueError):
        kpss_statistic([1.0, 2.0, 3.0, 4.0], lags=2_000_000)
    with pytest.raises(ValueError):
        kpss_statistic([1.0, 2.0, 3.0, 4.0], lags=-1)


def test_mutual_information_tiny_joint() -> None:
    from cds.infotheory.measures import mutual_information

    value = mutual_information([[1e-200, 0.0], [0.0, 1.0]])
    assert math.isfinite(value)
    assert value == pytest.approx(6.6e-198, rel=0.05)


# --- Coverage for final-hunt branches -------------------------------------
def test_coverage_atomic_save_failure_preserves_directory(tmp_path: Path) -> None:
    from cds.knowledge.graph import Concept, KnowledgeGraph
    from cds.knowledge.notes import Notebook

    target_dir = tmp_path / "adir"
    target_dir.mkdir()
    graph = KnowledgeGraph(name="g")
    graph.concepts["A"] = Concept(name="A", description="a", tags=[])
    with pytest.raises(OSError):
        graph.save(target_dir)
    assert target_dir.is_dir()
    assert [p.name for p in tmp_path.iterdir()] == ["adir"]
    with pytest.raises(OSError):
        Notebook(name="n").save(target_dir)
    assert [p.name for p in tmp_path.iterdir()] == ["adir"]


def test_coverage_graph_deep_load_and_relation_weight() -> None:
    from cds.knowledge.graph import Relation

    with pytest.raises(ValueError, match="finite"):
        Relation(source="A", target="B", kind="k", weight=10**400)
    with pytest.raises(ValueError, match="Invalid relation weight"):
        Relation.from_dict({"source": "A", "target": "B", "kind": "k", "weight": 10**400})


def test_coverage_deep_loads(tmp_path: Path) -> None:
    from cds.knowledge.graph import KnowledgeGraph
    from cds.knowledge.notes import Notebook
    from cds.nlp.bpe import BPETokenizer

    deep = tmp_path / "deep.json"
    deep.write_text("[" * 50000 + "]" * 50000, encoding="utf-8")
    with pytest.raises(ValueError, match="too deeply"):
        KnowledgeGraph.load(deep)
    with pytest.raises(ValueError, match="too deeply"):
        Notebook.load(deep)
    with pytest.raises(ValueError, match="too deeply"):
        BPETokenizer.load(deep)
    with pytest.raises(ValueError):
        Notebook.from_dict(5)  # type: ignore[arg-type]


def test_coverage_bpe_merge_and_vocab_validation() -> None:
    from cds.nlp.bpe import BPEMerge, BPETokenizer

    with pytest.raises(ValueError, match="expected object"):
        BPEMerge.from_dict(5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vocab keys"):
        BPETokenizer(vocab={1: 0})  # type: ignore[dict-item]


def test_coverage_evaluator_and_infotheory_huge() -> None:
    from cds.hypothesis.evaluator import HypothesisEvaluator
    from cds.infotheory.measures import entropy

    with pytest.raises(ValueError, match="alpha"):
        HypothesisEvaluator(alpha=10**400)
    with pytest.raises(ValueError):
        entropy([10**400])


def test_coverage_modeling_base_huge_constant() -> None:
    from cds.modeling._base import _coerce

    with pytest.raises(ValueError, match="finite"):
        _coerce(10**400)


def test_coverage_svd_extreme_scale() -> None:
    from cds.math_utils.svd import svd

    result = svd([[1e308]])
    assert result.singular_values == [1e308]


def test_coverage_manifest_deep_and_canonicalize() -> None:
    from cds.provenance.manifest import RunManifest, canonical_sha256

    with pytest.raises(ValueError, match="too deeply"):
        RunManifest.from_json("[" * 50000 + "]" * 50000)
    deep: list[object] = []
    current: list[object] = deep
    for _ in range(300):
        nxt: list[object] = []
        current.append(nxt)
        current = nxt
    with pytest.raises(ValueError, match="too deeply"):
        canonical_sha256(deep)


def test_coverage_streaming_csv_validation(tmp_path: Path) -> None:
    from cds.data_io.streaming import iter_csv_batches

    dup = tmp_path / "dup.csv"
    dup.write_text("a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        list(iter_csv_batches(dup))
    extra = tmp_path / "extra.csv"
    extra.write_text("a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ragged"):
        list(iter_csv_batches(extra))
    short = tmp_path / "short.csv"
    short.write_text("a,b\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ragged"):
        list(iter_csv_batches(short))


def test_coverage_loader_describe_ragged() -> None:
    from cds.data_analysis.loader import DataTable

    table = DataTable(headers=["a", "b"], rows=[["1"]])
    with pytest.raises(ValueError, match="ragged"):
        table.describe()


def test_coverage_viz_and_cli_plot_nan(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main
    from cds.data_analysis.viz import plot_line

    with pytest.raises(ValueError, match="finite"):
        plot_line([float("nan"), 1.0])
    assert main(["plot", "nan,1"]) == 1


def test_coverage_sample_nonfinite_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    from cds.cli import main

    assert main(["sample", "exponential", "--lam", "5e-324", "-n", "2", "--seed", "1"]) == 1


def test_coverage_gaussian_pdf_tiny_sigma() -> None:
    from cds.probability.distributions import gaussian_pdf

    assert gaussian_pdf(1.0, 0.0, 1e-320) == 0.0
    with pytest.raises((TypeError, ValueError)):
        gaussian_pdf(1.0, 0.0, float("nan"))


def test_coverage_quadrature_validation() -> None:
    from cds.numerical_integration.quadrature import romberg

    with pytest.raises(ValueError):
        romberg(lambda x: x, -1e308, 1e308)


def test_coverage_regression_constant_y() -> None:
    from cds.stats.regression import linear_regression

    result = linear_regression([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
    assert result.slope == 0.0


def test_coverage_autocorrelation_constant() -> None:
    from cds.stats.time_series import autocorrelation

    assert autocorrelation([3.0, 3.0, 3.0], lag=1) == 0.0


def test_coverage_adequacy_type_validation() -> None:
    from cds.validation.adequacy import DataRequirement

    with pytest.raises(ValueError, match="min_observations_per_parameter"):
        DataRequirement(min_observations_per_parameter="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_missing_fraction"):
        DataRequirement(max_missing_fraction="x")  # type: ignore[arg-type]


def test_coverage_validation_check_name_message() -> None:
    from cds.validation.report import CheckStatus

    with pytest.raises(ValueError, match="name"):
        ValidationCheck(name="", status=CheckStatus.PASS, message="m")
    with pytest.raises(ValueError, match="message"):
        ValidationCheck(name="x", status=CheckStatus.PASS, message=5)  # type: ignore[arg-type]


def test_coverage_eta_and_bonferroni_type_validation() -> None:
    from cds.stats.hypothesis_tests import bonferroni_corrected_alpha, eta_squared_from_f

    with pytest.raises(ValueError, match="F statistic"):
        eta_squared_from_f("x", 1, 1)  # type: ignore[arg-type]
    assert eta_squared_from_f(0.0, 1, 1) == 0.0
    with pytest.raises(ValueError, match="alpha"):
        bonferroni_corrected_alpha("0.05", 2)  # type: ignore[arg-type]


def test_coverage_power_huge_n() -> None:
    from cds.stats.power import power_t_test

    with pytest.raises(ValueError):
        power_t_test(0.5, 10**400)


def test_coverage_per_label_prf_branches() -> None:
    from cds.ml.metrics import _per_label_prf

    result = _per_label_prf(["x", "a"], ["x", "b"], ["a", "b", "c"])
    assert result["a"].recall == 0.0
    assert result["b"].precision == 0.0
    assert result["c"].f1 == 0.0
    # True/pred labels outside the requested set exercise the miss branches.
    _per_label_prf(["x"], ["a"], ["a"])
    _per_label_prf(["a"], ["x"], ["a"])


def test_coverage_bpe_atomic_save_failure(tmp_path: Path) -> None:
    from cds.nlp.bpe import BPETokenizer

    target_dir = tmp_path / "adir"
    target_dir.mkdir()
    with pytest.raises(OSError):
        BPETokenizer(vocab={"a": 0}).save(target_dir)
    assert [p.name for p in tmp_path.iterdir()] == ["adir"]


def test_coverage_hypothesis_tests_huge_int() -> None:
    from cds.stats.hypothesis_tests import one_sample_ttest

    with pytest.raises(ValueError, match="finite"):
        one_sample_ttest([10**400, 1.0])
