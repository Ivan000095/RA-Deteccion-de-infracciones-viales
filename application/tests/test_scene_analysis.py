import unittest
from scene_analysis import summarize


def cnn(candidate, confidence=85, margin=60, unknown=False):
    return {"class": candidate, "confidence": confidence, "margin": margin, "is_unknown": unknown}


def light(state):
    return {"class": "traffic light", "light": {"state": state}}


class SceneTests(unittest.TestCase):
    def test_weak_prediction(self):
        result = summarize(cnn("stop_violation", 30.84, .65), [{"class": "stop sign"}])
        self.assertEqual(result["decision"], "uncertain")
        self.assertEqual(result["context"]["stop_signs"], 1)

    def test_support_does_not_override_low_confidence(self):
        result = summarize(cnn("red_light_violation", 44, 18), [{"class": "car"}, light("red")])
        self.assertEqual(result["decision"], "uncertain")
        self.assertEqual(result["context_support"], "supported")

    def test_small_margin(self):
        result = summarize(cnn("red_light_violation", 52, 4), [{"class": "car"}, light("red")])
        self.assertEqual(result["decision"], "uncertain")

    def test_yolo_changes_decision_not_cnn(self):
        prediction = cnn("red_light_violation")
        original = prediction.copy()
        red = summarize(prediction, [{"class": "car"}, light("red")])
        green = summarize(prediction, [{"class": "car"}, light("green")])
        self.assertEqual(red["decision"], "context_supported")
        self.assertEqual(green["decision"], "insufficient_context")
        self.assertNotEqual(red["title"], green["title"])
        self.assertEqual(prediction, original)
        self.assertFalse(red["verified_violation"])
        self.assertFalse(green["verified_violation"])

    def test_mixed_lights(self):
        result = summarize(cnn("red_light_violation"), [{"class": "car"}, light("red"), light("green")])
        self.assertEqual(result["decision"], "ambiguous_context")

    def test_missing_vehicle(self):
        result = summarize(cnn("red_light_violation"), [light("red")])
        self.assertEqual(result["decision"], "insufficient_context")

    def test_unknown_light(self):
        result = summarize(cnn("red_light_violation"), [{"class": "car"}, {"class": "traffic light"}])
        self.assertEqual(result["decision"], "insufficient_context")

    def test_missing_light(self):
        result = summarize(cnn("red_light_violation"), [{"class": "car"}])
        self.assertEqual(result["decision"], "insufficient_context")

    def test_stop_requires_both(self):
        prediction = cnn("stop_violation")
        for detections in ([], [{"class": "car"}], [{"class": "stop sign"}]):
            with self.subTest(detections=detections):
                self.assertEqual(summarize(prediction, detections)["decision"], "insufficient_context")
        result = summarize(prediction, [{"class": "car"}, {"class": "stop sign"}])
        self.assertEqual(result["decision"], "context_supported")
        self.assertFalse(result["verified_violation"])

    def test_normal(self):
        result = summarize(cnn("normal"), [{"class": "car"}, light("red")])
        self.assertEqual(result["decision"], "normal_suggested")
        self.assertFalse(result["verified_violation"])

    def test_unknown(self):
        result = summarize(cnn("unknown", 0, 0, True), [{"class": "car"}, light("red")])
        self.assertEqual(result["decision"], "unidentified")

    def test_cnn_not_evaluated(self):
        prediction = cnn("unknown", 0, 0, True)
        prediction["evaluated"] = False
        result = summarize(prediction, [])
        self.assertEqual(result["decision"], "insufficient_context")
        self.assertFalse(result["verified_violation"])

    def test_crosswalk_limit(self):
        result = summarize(cnn("crosswalk_violation"), [{"class": "car"}, {"class": "person"}])
        self.assertEqual(result["decision"], "not_verifiable")
        self.assertIn("no reconoce el paso peatonal", result["evidence"])
        self.assertFalse(result["verified_violation"])
