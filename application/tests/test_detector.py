import base64
import io
import unittest
from flask import Flask
from PIL import Image
from detector import read_image, UploadError, annotate, detection_image


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)

    def sample(self):
        data = io.BytesIO()
        Image.new('RGB', (100, 100), 'white').save(data, 'PNG')
        data.seek(0)
        return {'image': (data, 'sample.png')}

    def test_missing(self):
        with self.app.test_request_context('/', method='POST'):
            with self.assertRaises(UploadError):
                read_image()

    def test_invalid(self):
        with self.app.test_request_context('/', method='POST', data={'image': (io.BytesIO(b'bad'), 'x.png')}):
            with self.assertRaises(UploadError):
                read_image()

    def test_image(self):
        with self.app.test_request_context('/', method='POST', data=self.sample()):
            self.assertEqual(read_image().size, (100, 100))

    def test_annotation(self):
        im = Image.new('RGB', (100, 100), 'white')
        encoded = annotate(im, [{'class': 'stop sign', 'label': 'Señal de alto', 'confidence': 90., 'box': [10, 10, 80, 80]}])
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(encoded))).size, (100, 100))

    def test_resize(self):
        self.assertEqual(detection_image(Image.new('RGB', (2560, 1280))).size, (1280, 640))
