import base64
import io
import unittest
from unittest.mock import patch
from flask import Flask
from PIL import Image
from detector import traffic_bp

class DetectorTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__, template_folder='../templates')
        app.register_blueprint(traffic_bp)
        self.client = app.test_client()
    def sample(self):
        data = io.BytesIO()
        Image.new('RGB', (100, 100), 'white').save(data, 'PNG')
        data.seek(0)
        return {'image': (data, 'sample.png')}
    def test_missing(self):
        self.assertEqual(self.client.post('/detect').status_code, 400)
    def test_invalid(self):
        self.assertEqual(self.client.post('/detect', data={'image': (io.BytesIO(b'bad'), 'x.png')}).status_code, 400)
    def test_response(self):
        with patch('detector.detect_objects', return_value=[{'class':'stop sign','label':'Señal de alto','confidence':90.0,'box':[10,10,80,80]}]):
            response = self.client.post('/detect', data=self.sample())
            self.assertEqual(response.status_code, 200)
            data=response.get_json()
            self.assertEqual(data['detections'][0]['class'], 'stop sign')
            self.assertEqual(Image.open(io.BytesIO(base64.b64decode(data['image']))).size, (100,100))
            self.assertIn('Sin evaluación', data['status'])
    def test_missing_weights(self):
        with patch('detector.detect_objects', side_effect=FileNotFoundError('Falta modelo')):
            self.assertEqual(self.client.post('/detect', data=self.sample()).status_code, 503)
    def test_empty(self):
        with patch('detector.detect_objects', return_value=[]):
            self.assertEqual(self.client.post('/detect', data=self.sample()).get_json()['detections'], [])

if __name__ == '__main__':
    unittest.main()
