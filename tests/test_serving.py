import json
import unittest
from uuid import uuid4

import pandas as pd

from fraud_detection.api import create_app
from fraud_detection.artifacts import verify_bundle_in_subprocess
from fraud_detection.schema import FEATURE_COLUMNS, separate_features_and_labels, validate_features

from tests.fixture_release import ROOT, create_fixture_release, write_fixture_config


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame([{name: 1.0 for name in FEATURE_COLUMNS}])

    def test_rejects_wrong_order_and_invalid_values(self):
        variants = (
            self.features[list(reversed(FEATURE_COLUMNS))],
            self.features.drop(columns="V1"),
            self.features.assign(V1=float("inf")),
            self.features.assign(Amount=-1),
        )
        for variant in variants:
            with self.subTest(columns=list(variant.columns)), self.assertRaises(ValueError):
                validate_features(variant)

    def test_labels_are_separated_and_provenance_is_rejected(self):
        labeled = self.features.assign(Class=1)
        features, labels = separate_features_and_labels(labeled)
        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        self.assertEqual(labels.tolist(), [1])
        for variant in (labeled, self.features.assign(source_row_id=17)):
            with self.assertRaises(ValueError):
                validate_features(variant)


async def request(app, path, body=None):
    """Call a JSON endpoint through the standard ASGI request interface."""
    messages = []
    payload = json.dumps(body).encode() if body is not None else b""

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET" if body is None else "POST", "scheme": "http", "path": path,
        "root_path": "", "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    await app(scope, receive, send)
    response = b"".join(message.get("body", b"") for message in messages)
    return messages[0]["status"], json.loads(response)


class ServingTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = ROOT / ".runtime" / "unit-tests" / uuid4().hex
        cls.release = create_fixture_release(cls.work / "fixture")
        cls.config = cls.work / "serving.toml"
        write_fixture_config(cls.config, cls.release, max_batch_size=2)
        cls.parity = json.loads((cls.work / "fixture" / "parity_fixture.json").read_text(encoding="utf-8"))
        cls.features = dict(zip(FEATURE_COLUMNS, cls.parity["rows"][0], strict=True))

    def test_pickle_reload_matches_exported_scores(self):
        report = verify_bundle_in_subprocess(ROOT / self.release["release_dir"])
        self.assertEqual(report["status"], "passed")
        self.assertTrue(report["decisions_match"])

    async def test_ready_model_serves_single_and_bounded_batch(self):
        app = create_app(ROOT, self.config)
        async with app.router.lifespan_context(app):
            self.assertEqual(await request(app, "/health"), (200, {"status": "ok"}))
            self.assertEqual(await request(app, "/ready"), (200, {"status": "ready", "model_version": "fixture"}))
            status, model = await request(app, "/model-info")
            self.assertEqual(status, 200)
            self.assertEqual(model["feature_columns"], list(FEATURE_COLUMNS))
            status, result = await request(app, "/predict", dict(reversed(self.features.items())))
            self.assertEqual(status, 200)
            self.assertAlmostEqual(result["fraud_score"], self.parity["scores"][0], places=12)
            self.assertEqual(result["decision"], self.parity["decisions"][0])
            status, batch = await request(app, "/predict-batch", {"transactions": [self.features] * 2})
            self.assertEqual(status, 200)
            self.assertEqual(len(batch["results"]), 2)
            self.assertAlmostEqual(batch["results"][0]["fraud_score"], result["fraud_score"], places=12)
            oversized = await request(app, "/predict-batch", {"transactions": [self.features] * 3})
            self.assertEqual(oversized[0], 422)

    async def test_prediction_rejects_labels_provenance_and_bad_features(self):
        app = create_app(ROOT, self.config)
        invalid_rows = (
            {**self.features, "Class": 1},
            {**self.features, "source_row_id": 1},
            {key: value for key, value in self.features.items() if key != "V1"},
            {**self.features, "V1": float("inf")},
        )
        async with app.router.lifespan_context(app):
            for row in invalid_rows:
                self.assertEqual((await request(app, "/predict", row))[0], 422)

    async def test_wrong_digest_leaves_model_unready(self):
        config = self.work / "invalid.toml"
        write_fixture_config(config, {**self.release, "model_sha256": "0" * 64})
        app = create_app(ROOT, config)
        with self.assertLogs("fraud_detection.api", level="ERROR"):
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/health"))[0], 200)
                self.assertEqual((await request(app, "/ready"))[0], 503)
                self.assertEqual((await request(app, "/predict", self.features))[0], 503)
