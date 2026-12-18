"""Full-history discovery, isolated from evaluation scope."""
import pytest

from test_prospective_comparison import A, B, FIRST, LATEST, mutate, put
from test_prospective_evaluation import _isolate_ledger_env, _make_sub, _new_ledger, _prov
from src import prospective_evaluation as ev
from src.prospective_comparison import ComparisonConfig, select_paired_forecasts
from src.prospective_evaluation_view import extract_filter_options


@pytest.mark.parametrize("outer,middle", [(A, B), (B, A)])
@pytest.mark.parametrize("policy,revision", [(FIRST, 1), (LATEST, 3)])
def test_hidden_release(tmp_path, outer, middle, policy, revision):
    ledger, _, path = _new_ledger(tmp_path)
    for model, p in [(outer, .8), (middle, .65), (outer, .7)]:
        put(ledger, model, prob_a=p)
    overview = ev.evaluate_prospective_ledger(path, ev.EvaluationConfig(policy=policy))
    assert tuple(extract_filter_options(overview).model_fingerprints) == (outer,)
    pair, = select_paired_forecasts(path, ComparisonConfig(outer, middle, policy)).pairs
    assert (pair.reference.revision_number, pair.candidate.revision_number) == (revision, 2)
    from src.prospective_comparison_catalog import discover_catalog
    assert [r.fingerprint for r in discover_catalog(path).releases] == [A, B]


def test_all_versions_and_exclusions(tmp_path):
    from src.prospective_comparison_catalog import discover_catalog
    ledger, clock, path = _new_ledger(tmp_path)
    assert not discover_catalog(path).releases
    put(ledger, A)
    clock.advance(seconds=3)
    ledger.record_forecast(_make_sub(provenance=_prov(fingerprint=A, model_version="2")))
    rec = put(ledger, B, is_historical_replay=True, fa_prior=0)
    clock.advance(days=6)
    put(ledger, B, fa_id="late")
    before = path.read_bytes()
    catalog = discover_catalog(path)
    a, b = catalog.releases
    assert (a.versions, a.revisions, a.matchups) == (("1.0", "2"), 2, 1)
    assert a.first < a.last
    assert (b.revisions, b.matchups) == (2, 2)
    assert rec.event_name in dict(catalog.events)[rec.event_id]
    assert path.read_bytes() == before


def test_corrupt_digest(tmp_path):
    from src.prospective_comparison_catalog import CatalogError, discover_catalog
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    mutate(path, "forecasts", "model_artifact_fingerprint=?", ("x"*64,))
    with pytest.raises(CatalogError):
        discover_catalog(path)
