import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from app import app


class IntegratedTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def sample(self):
        data = io.BytesIO()
        Image.new('RGB', (100, 100), 'white').save(data, 'PNG')
        data.seek(0)
        return {'image': (data, 'sample.png')}

    def test_routes(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.post('/analyze').status_code, 404)

    def test_invalid(self):
        self.assertEqual(self.client.post('/predict').status_code, 400)

    def test_both_models(self):
        cnn = Mock()
        cnn.predict.return_value = np.array([[.22, .26, .44, .08]], dtype=np.float32)
        boxes = [{'class': 'car', 'label': 'Automóvil', 'confidence': 90., 'box': [5, 5, 50, 50]}]
        with patch('app.detect_objects', return_value=boxes) as yolo, patch('app.model', cnn):
            response = self.client.post('/predict', data=self.sample())
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertEqual(data['class'], 'red_light_violation')
            self.assertEqual(data['assessment']['level'], 'uncertain')
            self.assertFalse(data['assessment']['verified_violation'])
            self.assertEqual(data['detections'], boxes)
            self.assertEqual(data['filter_source'], 'YOLO')
            self.assertEqual(cnn.predict.call_args.args[0].shape, (1, 260, 260, 3))
            yolo.assert_called_once()

    def test_no_road_objects_skips_cnn(self):
        cnn = Mock()
        for boxes in ([], [{'class': 'person', 'label': 'Persona', 'confidence': 90., 'box': [5, 5, 50, 50]}]):
            with self.subTest(boxes=boxes), patch('app.detect_objects', return_value=boxes), patch('app.model', cnn):
                response = self.client.post('/predict', data=self.sample())
                self.assertEqual(response.status_code, 200)
                data = response.get_json()
                self.assertFalse(data['evaluated'])
                self.assertTrue(data['is_unknown'])
                self.assertEqual(data['probabilities'], {})
                self.assertEqual(data['assessment']['decision'], 'insufficient_context')
                cnn.predict.assert_not_called()

    def test_sign_alone_runs_cnn(self):
        cnn = Mock()
        cnn.predict.return_value = np.array([[.05, .05, .05, .85]])
        boxes = [{'class': 'stop sign', 'label': 'Alto', 'confidence': 90., 'box': [5, 5, 50, 50]}]
        with patch('app.detect_objects', return_value=boxes), patch('app.model', cnn):
            data = self.client.post('/predict', data=self.sample()).get_json()
            self.assertTrue(data['evaluated'])
            self.assertEqual(data['assessment']['decision'], 'insufficient_context')
            cnn.predict.assert_called_once()

    def test_missing_model(self):
        with patch('app.detect_objects', side_effect=FileNotFoundError('Falta modelo')):
            self.assertEqual(self.client.post('/predict', data=self.sample()).status_code, 503)
