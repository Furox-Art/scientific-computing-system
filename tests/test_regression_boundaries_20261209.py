"""Regression tests for boundary-validation hardening (2026-12-09)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cds.core._numeric import (
    finite_number,
    finite_numbers,
    integer_at_least,
)


class TestCoreHelpers:
    def test_finite_number_accepts_int_and_float(self) -> None:
        assert finite_number(3, "x") == 3.0
        assert finite_number(2.5, "x") == 2.5

    @pytest.mark.parametrize("bad", [True, "2", None, [1]])
    def test_finite_number_rejects_non_numbers(self, bad: object) -> None:
        with pytest.raises(TypeError):
            finite_number(bad, "x")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 10**400])
    def test_finite_number_rejects_non_finite(self, bad: object) -> None:
        with pytest.raises(ValueError):
            finite_number(bad, "x")

    def test_finite_numbers_validates_each_element(self) -> None:
        assert finite_numbers([1, 2.5], "xs") == [1.0, 2.5]
        with pytest.raises(TypeError):
            finite_numbers([1, "2"], "xs")
        with pytest.raises(ValueError):
            finite_numbers([1, float("inf")], "xs")

    def test_integer_at_least(self) -> None:
        assert integer_at_least(3, "n", 1) == 3
        with pytest.raises(TypeError):
            integer_at_least(2.5, "n", 1)
        with pytest.raises(TypeError):
            integer_at_least(True, "n", 1)
        with pytest.raises(ValueError):
            integer_at_least(0, "n", 1)


class TestSolversRejectNonFinite:
    def test_rk45_rejects_nan_y0_and_tolerances(self) -> None:
        from cds.diffeq.solvers import rk45

        with pytest.raises(ValueError):
            rk45(lambda t, y: y, 0.0, float("nan"), 1.0)
        with pytest.raises(ValueError):
            rk45(lambda t, y: y, 0.0, 1.0, 1.0, atol=float("nan"))
        with pytest.raises(ValueError):
            rk45(lambda t, y: y, 0.0, 1.0, 1.0, rtol=-1.0)

    def test_euler_rejects_nan_derivative(self) -> None:
        from cds.diffeq.solvers import euler_method

        with pytest.raises(RuntimeError, match="non-finite"):
            euler_method(lambda t, y: float("nan"), 0.0, 1.0, 1.0)

    def test_rk4_and_midpoint_reject_nan_derivative(self) -> None:
        from cds.diffeq.solvers import midpoint_method, rk4

        with pytest.raises(RuntimeError, match="non-finite"):
            rk4(lambda t, y: float("inf"), 0.0, 1.0, 1.0)
        with pytest.raises(RuntimeError, match="non-finite"):
            midpoint_method(lambda t, y: float("nan"), 0.0, 1.0, 1.0)

    def test_rk45_rejects_nan_derivative(self) -> None:
        from cds.diffeq.solvers import rk45

        with pytest.raises(RuntimeError, match="non-finite"):
            rk45(lambda t, y: float("nan"), 0.0, 1.0, 1.0)

    def test_rk45_overflow_error_estimate_raises_instead_of_hanging(self) -> None:
        from cds.diffeq.solvers import rk45

        with pytest.raises(RuntimeError, match="NaN|non-finite"):
            rk45(lambda t, y: 1e308, 0.0, 1e308, 1.0)

    def test_rk45_system_rejects_nan_derivative_and_y0(self) -> None:
        from cds.diffeq.solvers import rk45_system

        with pytest.raises(ValueError, match="non-finite"):
            rk45_system(lambda t, y: [float("nan")], 0.0, [1.0], 1.0)
        with pytest.raises(ValueError):
            rk45_system(lambda t, y: [y[0]], 0.0, [float("nan")], 1.0)
        with pytest.raises(ValueError):
            rk45_system(lambda t, y: [y[0]], 0.0, [1.0], 1.0, atol=float("inf"))

    def test_rk45_system_overflow_error_estimate_raises(self) -> None:
        from cds.diffeq.solvers import rk45_system

        with pytest.raises(RuntimeError, match="NaN|non-finite"):
            rk45_system(lambda t, y: [1e308], 0.0, [1e308], 1.0)


class TestQuadratureValidation:
    def test_trapezoid_rejects_bad_n_and_bounds(self) -> None:
        from cds.numerical_integration.quadrature import trapezoid

        f = lambda x: x * x  # noqa: E731
        with pytest.raises(TypeError):
            trapezoid(f, 0.0, 1.0, n=True)
        with pytest.raises(TypeError):
            trapezoid(f, 0.0, 1.0, n=2.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            trapezoid(f, float("nan"), 1.0)
        with pytest.raises(ValueError):
            trapezoid(f, 0.0, float("inf"))

    def test_simpson_rejects_non_int_n(self) -> None:
        from cds.numerical_integration.quadrature import simpson

        with pytest.raises(TypeError):
            simpson(lambda x: x, 0.0, 1.0, n=10.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            simpson(lambda x: x, float("-inf"), 1.0, n=10)

    def test_adaptive_simpson_validates_tol_and_depth(self) -> None:
        from cds.numerical_integration.quadrature import adaptive_simpson

        f = lambda x: x * x  # noqa: E731
        for bad_tol in (float("nan"), 0.0, -1.0, float("inf")):
            with pytest.raises(ValueError):
                adaptive_simpson(f, 0.0, 1.0, tol=bad_tol)
        with pytest.raises(TypeError):
            adaptive_simpson(f, 0.0, 1.0, tol="1e-10")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            adaptive_simpson(f, 0.0, 1.0, max_depth=2.5)  # type: ignore[arg-type]
        assert adaptive_simpson(f, 0.0, 1.0, tol=1e-10, max_depth=10).value == pytest.approx(
            1 / 3, abs=1e-9
        )


class TestDescriptiveValidation:
    def test_mean_overflow_is_finite_and_exact(self) -> None:
        from cds.stats.descriptive import mean, median, stdev

        assert mean([1e308, 1e308]) == 1e308
        assert median([1e308, 1e308]) == 1e308
        assert stdev([1e308, 1e308]) == 0.0
        assert mean([1.0, 2.0, 3.0]) == 2.0

    def test_mean_and_median_reject_bad_values(self) -> None:
        from cds.stats.descriptive import mean, median

        with pytest.raises(ValueError):
            mean([float("inf"), 1.0])
        with pytest.raises(TypeError):
            mean(["2", 1.0])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            median([True, 1.0])

    def test_variance_ddof_validation_and_overflow(self) -> None:
        from cds.stats.descriptive import variance

        with pytest.raises(TypeError):
            variance([1.0, 2.0, 3.0], ddof=1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            variance([1.0, 2.0, 3.0], ddof=True)
        with pytest.raises(ValueError):
            variance([1.0, 2.0, 3.0], ddof=-1)
        with pytest.raises(OverflowError):
            variance([-1e308, 1e308], ddof=0)
        assert variance([0.0, 2e152], ddof=0) == pytest.approx(1e304)
        assert variance([1.0, 2.0, 3.0], ddof=0) == pytest.approx(2 / 3)

    def test_percentile_validation(self) -> None:
        from cds.stats.descriptive import percentile

        with pytest.raises(TypeError):
            percentile(["2", "1"], 50.0)  # type: ignore[list-item]
        with pytest.raises(TypeError):
            percentile([1.0, 2.0], True)
        with pytest.raises(ValueError):
            percentile([1.0, 2.0], float("nan"))
        with pytest.raises(ValueError):
            percentile([float("inf")], 50.0)


class TestStreamingValidation:
    def test_online_moments_reject_coerced_values(self) -> None:
        from cds.data_io.streaming import OnlineMoments

        moments = OnlineMoments()
        with pytest.raises(TypeError):
            moments.update("1.5")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            moments.update(True)
        with pytest.raises(ValueError):
            moments.update(10**400)
        moments.update(2)
        assert moments.mean == 2.0

    def test_streaming_fit_rejects_strings_and_overflow(self) -> None:
        from cds.data_io.streaming import StreamingLinearAccumulator

        acc = StreamingLinearAccumulator()
        with pytest.raises(TypeError):
            acc.update(["1.0"], 1.0)  # type: ignore[list-item]
        acc2 = StreamingLinearAccumulator()
        acc2.update([1e308], 1e308)
        acc2.update([1e308], 1e308)
        with pytest.raises(OverflowError):
            acc2.fit()


class TestDistributionValidation:
    def test_pmf_k_must_be_int(self) -> None:
        from cds.probability.distributions import binomial_pmf, geometric_pmf, poisson_pmf

        with pytest.raises(TypeError):
            binomial_pmf(2.5, 10, 0.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            binomial_pmf(True, 10, 0.5)
        with pytest.raises(TypeError):
            geometric_pmf(1.5, 0.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            poisson_pmf(2.5, 1.0)  # type: ignore[arg-type]
        assert binomial_pmf(2, 10, 0.5) > 0

    def test_sample_n_must_be_int(self) -> None:
        from cds.probability.distributions import uniform_sample

        with pytest.raises(TypeError):
            uniform_sample(0.0, 1.0, True)
        with pytest.raises(TypeError):
            uniform_sample(0.0, 1.0, 2.5)  # type: ignore[arg-type]

    def test_poisson_sample_large_lambda_is_unbiased(self) -> None:
        from cds.probability.distributions import poisson_sample

        samples = poisson_sample(200, lam=1000.0, seed=42)
        assert all(isinstance(v, int) and v >= 0 for v in samples)
        assert 900.0 < sum(samples) / len(samples) < 1100.0
        with pytest.raises(ValueError):
            poisson_sample(1, lam=float("inf"), seed=1)


class TestPowerAndCalculus:
    def test_power_proportion_degenerate_collapses_to_alpha(self) -> None:
        from cds.stats.power import power_proportion_test

        assert power_proportion_test(0.0, 0.0, 100) == pytest.approx(0.05)
        assert power_proportion_test(1.0, 1.0, 100) == pytest.approx(0.05)

    def test_calculus_integral_validates_n_and_bounds(self) -> None:
        from cds.math_utils.calculus import integral

        f = lambda x: x * x  # noqa: E731
        with pytest.raises(ValueError):
            integral(f, 0.0, 1.0, n=-2)
        with pytest.raises(ValueError):
            integral(f, 0.0, 1.0, n=0)
        with pytest.raises(TypeError):
            integral(f, 0.0, 1.0, n=2.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            integral(f, float("inf"), 1.0)
        assert integral(f, 0.0, 1.0, n=10) == pytest.approx(1 / 3, abs=1e-3)


class TestLinalgScaling:
    def test_norms_are_overflow_safe(self) -> None:
        from cds.math_utils.linalg import frobenius_norm, vector_norm

        assert vector_norm([1e308, 1e308]) == pytest.approx(math_hypot_1e308())
        assert frobenius_norm([[1e308, 1e308]]) == pytest.approx(math_hypot_1e308())
        assert vector_norm([0.0, 0.0]) == 0.0
        assert vector_norm([0.0, 0.0], p=3.0) == 0.0
        with pytest.raises(OverflowError):
            vector_norm([1.0, 1.0], p=0.0001)
        with pytest.raises(OverflowError):
            vector_norm([1e308, 1e308], p=1.0)
        with pytest.raises(ValueError):
            vector_norm([1.0], p=float("nan"))
        with pytest.raises(TypeError):
            vector_norm([1.0], p=True)

    def test_gram_schmidt_and_qr_handle_large_scales(self) -> None:
        from cds.math_utils.linalg import gram_schmidt, qr_decomposition

        basis = gram_schmidt([[1e308, 0.0], [0.0, 1e308]])
        assert basis == [[1.0, 0.0], [0.0, 1.0]]
        q, r = qr_decomposition([[1e308, 0.0], [0.0, 1e308]])
        assert q == [[-1.0, 0.0], [0.0, 1.0]]
        assert r == [[-1e308, 0.0], [0.0, 1e308]]
        with pytest.raises(ValueError):
            gram_schmidt([[float("nan"), 0.0]])


def math_hypot_1e308() -> float:
    import math

    return math.hypot(1e308, 1e308)


class TestFormulasValidation:
    def test_kinetic_and_gravitational(self) -> None:
        from cds.scientific.formulas import gravitational_force, kinetic_energy

        with pytest.raises(TypeError):
            kinetic_energy(True, 1.0)
        with pytest.raises(ValueError):
            kinetic_energy(float("inf"), 0.0)
        with pytest.raises(ValueError):
            kinetic_energy(-1.0, 1.0)
        with pytest.raises(ValueError):
            gravitational_force(1.0, 1.0, float("nan"))
        with pytest.raises(ValueError):
            gravitational_force(-1.0, 1.0, 1.0)
        with pytest.raises(ValueError):
            gravitational_force(1.0, 1.0, -1.0)

    def test_de_broglie_and_coulomb_domains(self) -> None:
        from cds.scientific.formulas import coulomb_force, de_broglie_wavelength

        with pytest.raises(OverflowError):
            de_broglie_wavelength(1e308, 1e308)
        with pytest.raises(ValueError):
            coulomb_force(1.0, 1.0, -1.0)

    def test_wave_photon_schwarzschild_escape(self) -> None:
        from cds.scientific.formulas import (
            escape_velocity,
            photon_energy,
            schwarzschild_radius,
            wave_frequency,
        )

        with pytest.raises(ValueError):
            wave_frequency(float("inf"))
        with pytest.raises(ValueError):
            photon_energy(-5e14)
        with pytest.raises(ValueError):
            schwarzschild_radius(-1.0)
        with pytest.raises(ValueError):
            escape_velocity(1.0, 0.0)
        with pytest.raises(ValueError):
            escape_velocity(-1.0, 1.0)

    def test_doppler_rejects_supersonic_source(self) -> None:
        from cds.scientific.formulas import doppler_frequency

        with pytest.raises(ValueError):
            doppler_frequency(1000.0, v_source=-400.0)
        assert doppler_frequency(1000.0) == pytest.approx(1000.0)


class TestSpecialAndAdvancedValidation:
    def test_gammp_betai_gammln_domains(self) -> None:
        from cds.math_utils.special import betai, gammln, gammp

        with pytest.raises(ValueError):
            gammp(float("nan"), 1.0)
        with pytest.raises(ValueError):
            gammp(1.0, float("inf"))
        with pytest.raises(ValueError):
            betai(0.0, 1.0, 0.5)
        with pytest.raises(ValueError):
            betai(1.0, 1.0, float("nan"))
        with pytest.raises(ValueError):
            gammln(0.0)

    def test_chi2_t_ppf_df_validation(self) -> None:
        from cds.probability._advanced import chi2_ppf, t_ppf

        with pytest.raises(ValueError):
            chi2_ppf(0.95, float("nan"))
        with pytest.raises(ValueError):
            t_ppf(0.975, float("inf"))
        assert chi2_ppf(0.95, 2.0) > 0

    def test_beta_credible_interval_validation(self) -> None:
        from cds.bayes.conjugate import beta_credible_interval

        with pytest.raises(ValueError):
            beta_credible_interval(float("nan"), 1.0)
        with pytest.raises(ValueError):
            beta_credible_interval(1.0, float("inf"))

    def test_entropy_base_validation(self) -> None:
        from cds.infotheory.measures import entropy

        with pytest.raises(ValueError):
            entropy([0.5, 0.5], base=float("nan"))
        with pytest.raises(ValueError):
            entropy([0.5, 0.5], base=float("inf"))


class TestGraphValidation:
    def test_add_edge_weight_validation(self) -> None:
        from cds.graph.algorithms import Graph

        g = Graph(3)
        with pytest.raises(TypeError):
            g.add_edge(0, 1, weight="1")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            g.add_edge(0, 1, weight=float("nan"))
        with pytest.raises(ValueError):
            g.add_edge(-1, 1)
        with pytest.raises(TypeError):
            g.add_edge(0, 1.5)  # type: ignore[arg-type]
        g.add_edge(0, 1, weight=2.0)

    def test_dijkstra_rejects_nonfinite_weights_in_adjacency(self) -> None:
        from cds.graph.algorithms import Graph, dijkstra

        g = Graph(2)
        g.adj[0] = [(1, float("nan"))]
        with pytest.raises(ValueError):
            dijkstra(g, 0)

    def test_has_cycle_deep_chain_no_recursion_error(self) -> None:
        from cds.graph.algorithms import Graph, has_cycle

        chain = Graph(3000, directed=True)
        for i in range(2999):
            chain.add_edge(i, i + 1)
        assert has_cycle(chain) is False


class TestModelingValidation:
    def test_constant_rejects_coercion(self) -> None:
        from cds.modeling._nodes import Constant, Variable

        with pytest.raises(TypeError):
            Constant("1.5")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Constant(True)
        with pytest.raises(ValueError):
            Constant(float("inf"))
        with pytest.raises(TypeError):
            Variable("x") + True

    def test_variable_evaluate_rejects_non_numeric_env(self) -> None:
        from cds.modeling._nodes import Variable

        with pytest.raises(TypeError):
            Variable("x").evaluate({"x": "ab"})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            Variable("x").evaluate({"x": float("nan")})
        assert Variable("x").evaluate({"x": 2}) == 2.0

    def test_deep_expression_evaluates_iteratively(self) -> None:
        from cds.modeling._nodes import Add, Constant, Variable

        expr = Variable("x")
        for _ in range(3000):
            expr = Add(Constant(1.0), expr)  # type: ignore[assignment]
        assert expr.evaluate({"x": 1.0}) == 3001.0
        assert expr.variables() == {"x"}


class TestCoercionSites:
    def test_causal_rejects_string_outcomes(self) -> None:
        from cds.causal import randomized_mean_effect

        with pytest.raises(TypeError):
            randomized_mean_effect(["5", "7"], ["1", "3"], randomized=True)  # type: ignore[list-item]

    def test_drift_rejects_string_samples(self) -> None:
        from cds.validation.drift import empirical_ks_distance

        with pytest.raises(TypeError):
            empirical_ks_distance(["1", "2"], [1.0, 2.0])  # type: ignore[list-item]

    def test_bonferroni_rejects_string_and_bool(self) -> None:
        from cds.stats.multiple_testing import bonferroni

        with pytest.raises(TypeError):
            bonferroni(["0.01"])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            bonferroni([True])

    """Pin that the `cds modules` catalog covers every public feature module."""
    from pathlib import Path

    from cds.cli._system_info import _MODULE_INFO

    root = Path(__file__).resolve().parents[1] / "src" / "cds"
    subpackages = {p.name for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"}
    feature = (subpackages | {"causal", "sensitivity"}) - {"cli"}
    catalog = {name.removeprefix("cds.") for name, _desc in _MODULE_INFO}
    assert catalog == feature


class TestKnowledgeAndManifest:
    def test_concept_from_dict_missing_keys_is_value_error(self) -> None:
        from cds.knowledge.graph import Concept, KnowledgeGraph, Relation

        with pytest.raises(ValueError):
            Concept.from_dict({"name": "a"})
        with pytest.raises(ValueError):
            Relation.from_dict({"source": "a"})
        with pytest.raises(ValueError):
            KnowledgeGraph.from_dict({"name": "g"})
        with pytest.raises(ValueError):
            Relation(source="a", target="b", kind="k", weight=float("inf"))
        with pytest.raises(TypeError):
            Relation(source="a", target="b", kind="k", weight="x")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Relation.from_dict({"source": "a", "target": "b", "kind": "k", "weight": float("inf")})

    def test_note_and_bpe_from_dict_missing_keys_is_value_error(self) -> None:
        from cds.knowledge.notes import Note
        from cds.nlp.bpe import BPEMerge

        with pytest.raises(ValueError):
            Note.from_dict({"id": "1"})
        with pytest.raises(ValueError):
            BPEMerge.from_dict({"pair": ["a", "b"]})

    def test_load_rejects_duplicate_json_keys(self, tmp_path: Path) -> None:
        from cds.knowledge.graph import KnowledgeGraph
        from cds.provenance.manifest import RunManifest

        kg_file = tmp_path / "kg.json"
        kg_file.write_text(
            '{"name": "first", "name": "second", "concepts": [], "relations": []}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            KnowledgeGraph.load(kg_file)
        manifest = RunManifest(
            question="first",
            run_id="run-1",
            created_utc="2026-01-01T00:00:00+00:00",
            decisions=[],
        )
        payload = manifest.to_json()
        dup = payload.replace('"question": "first"', '"question": "second", "question": "first"', 1)
        assert dup != payload
        with pytest.raises(ValueError):
            RunManifest.from_json(dup)

    def test_canonical_sha256_distinguishes_key_types(self) -> None:
        from cds.provenance.manifest import canonical_sha256

        assert canonical_sha256({1: "a", "1": "b"}) != canonical_sha256({"1": "b"})

    def test_bpe_load_rejects_non_object_json(self, tmp_path: Path) -> None:
        from cds.knowledge.notes import Notebook
        from cds.nlp.bpe import BPETokenizer

        dup_nb = tmp_path / "nb.json"
        dup_nb.write_text('{"name": "a", "name": "b", "notes": []}', encoding="utf-8")
        with pytest.raises(ValueError):
            Notebook.load(dup_nb)
        dup_bpe = tmp_path / "bpe-dup.json"
        dup_bpe.write_text('{"vocab": {"a": 0}, "vocab": {"b": 0}, "merges": []}', encoding="utf-8")
        with pytest.raises(ValueError):
            BPETokenizer.load(dup_bpe)

        bad = tmp_path / "bpe.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError):
            BPETokenizer.load(bad)
        bad2 = tmp_path / "pkg.json"
        bad2.write_text('{"name": "pkg", "version": "1"}', encoding="utf-8")
        with pytest.raises(ValueError):
            BPETokenizer.load(bad2)


class TestLoaderDatasetUnits:
    def test_load_csv_empty_and_ragged(self, tmp_path: Path) -> None:
        from cds.data_analysis.loader import load_csv

        empty = tmp_path / "empty.csv"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            load_csv(empty)
        ragged = tmp_path / "ragged.csv"
        ragged.write_text("a,b\n1,2\n3\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_csv(ragged)

    def test_column_as_float_rejects_nonfinite(self, tmp_path: Path) -> None:
        from cds.data_analysis.loader import load_csv

        table_file = tmp_path / "t.csv"
        table_file.write_text("a\ninf\n", encoding="utf-8")
        table = load_csv(table_file)
        with pytest.raises(ValueError):
            table.column_as_float("a")

    def test_dataset_tail_zero_is_empty(self) -> None:
        from cds.data_analysis.dataset import DataSet

        ds = DataSet([{"a": 1}, {"a": 2}])
        assert ds.tail(0).to_list() == []
        with pytest.raises(ValueError):
            ds.tail(-1)
        with pytest.raises(ValueError):
            DataSet([{"a": 1}, {"b": 2}])

    def test_quantity_and_unit_reject_bool_and_str(self) -> None:
        from cds.units.core import METER, Quantity, Unit

        with pytest.raises(TypeError):
            Quantity(True, METER)
        with pytest.raises(TypeError):
            Unit("x", True, METER.dimension)
        q = Quantity(2.0, METER)
        with pytest.raises(TypeError):
            q * "3"  # type: ignore[operator]

    def test_scientific_array_shape_rejects_fractional(self) -> None:
        from cds.data_io.scientific import _array_shape

        class FakeArray:
            shape = (2.9, True)

        with pytest.raises(TypeError):
            _array_shape(FakeArray())
