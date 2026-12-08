import numpy as np

from robotune.predictor import Featurizer, Predictor, PredictorConfig, evaluate

STAGES = ("vision", "prefill", "action")


def _split(table, n, seed=0):
    idx = np.random.default_rng(seed).permutation(len(table))
    return table.iloc[idx[:n]], table.iloc[idx[n:]].reset_index(drop=True)


def test_featurizer_shapes(space, feature_fn):
    feat = Featurizer(space, feature_fn)
    x = feat.transform(space.configs()[:10])
    assert x.shape == (10, len(feat.names))
    assert "num_steps" in feat.names and "precision=bf16" in feat.names and np.isfinite(x).all()


def test_stagewise_model_learns_from_few_samples(space, feature_fn, table):
    train, test = _split(table, 40)
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=4)).fit(train)
    pred = model.predict(test[list(space.names)].to_dict("records"))
    m = evaluate(pred, test)
    assert m["latency_mape"] < 12, m
    assert m["memory_mape"] < 8, m
    assert m["latency_spearman"] > 0.95, m


def test_stage_structure_beats_monolithic_with_little_data(space, feature_fn, table):
    errs = {True: [], False: []}
    for seed in range(4):
        train, test = _split(table, 16, seed)
        for structured in (True, False):
            cfg = PredictorConfig(n_members=2, structured=structured, seed=seed)
            model = Predictor(space, feature_fn, STAGES, cfg).fit(train)
            pred = model.predict(test[list(space.names)].to_dict("records"))
            errs[structured].append(evaluate(pred, test)["latency_mape"])
    assert np.mean(errs[True]) < np.mean(errs[False])


def test_predictions_are_positive_and_intervals_ordered(space, feature_fn, table):
    train, test = _split(table, 12)
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=3)).fit(train)
    pred = model.predict(test[list(space.names)].to_dict("records")[:100])
    for col in ("e2e_p95", "mem_gb", "rmse"):
        assert (pred[col] > 0).all()
        assert (pred[f"{col}_lo"] <= pred[col]).all() and (pred[col] <= pred[f"{col}_hi"]).all()
    assert np.allclose(pred["vision_ms"] + pred["prefill_ms"] + pred["action_ms"] > 0, True)


def test_probability_is_monotone_in_the_limit(space, feature_fn, table):
    train, test = _split(table, 30)
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=3)).fit(train)
    pred = model.predict(test[list(space.names)].to_dict("records")[:200])
    loose = model.prob_within(pred, {"latency": 80.0, "memory": None, "quality": None})
    tight = model.prob_within(pred, {"latency": 20.0, "memory": None, "quality": None})
    both = model.prob_within(pred, {"latency": 20.0, "memory": 1.0, "quality": 0.03})
    assert ((0 <= tight) & (tight <= loose) & (loose <= 1)).all()
    assert (both <= tight + 1e-12).all()


def test_fit_with_one_or_two_samples_falls_back_to_the_mean(space, feature_fn, table):
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=2)).fit(table.iloc[:2])
    pred = model.predict(space.configs()[:5])
    assert np.isfinite(pred["e2e_p95"]).all()


def test_missing_metric_is_tolerated(space, feature_fn, table):
    """A device that cannot report memory must not break latency/quality prediction."""
    train, test = _split(table, 30)
    train = train.assign(mem_gb=np.nan)
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=2)).fit(train)
    pred = model.predict(test[list(space.names)].to_dict("records")[:50])
    assert np.isfinite(pred["e2e_p95"]).all() and pred["mem_gb"].isna().all()
    assert (model.prob_within(pred, {"latency": 50.0, "memory": None, "quality": None}) > 0).any()
    assert (model.prob_within(pred, {"latency": 50.0, "memory": 1.0, "quality": None}) == 0).all()


def test_unseen_knob_values_get_wider_uncertainty(space, feature_fn, table):
    """Trees cannot extrapolate to a precision they never saw; the predictor must say so."""
    seen_only = table[table["precision"].isin(["mixed", "fp32", "fp32_tf32"])]
    train, _ = _split(seen_only, 30)
    model = Predictor(space, feature_fn, STAGES, PredictorConfig(n_members=3)).fit(train)
    base = {**space.default(), "num_steps": int(train["num_steps"].iloc[0])}
    pred = model.predict([{**base, "precision": "mixed"}, {**base, "precision": "bf16"}])
    assert list(pred["unseen_levels"]) == [0.0, 1.0]
    assert pred["latency_sd"].iloc[1] > pred["latency_sd"].iloc[0] + 0.3
    tight = float(pred["e2e_p95"].iloc[0]) * 0.7  # a limit the seen config clearly misses
    p = model.prob_within(pred, {"latency": tight, "memory": None, "quality": None})
    assert p[1] > p[0]  # the unknown level keeps a real chance, the known one does not
