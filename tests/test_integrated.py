import io
import unittest
from unittest.mock import patch
from PIL import Image
from app import app

class IntegratedTests(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()
    def sample(self):
        data=io.BytesIO()
        Image.new('RGB',(100,100),'white').save(data,'PNG')
        data.seek(0)
        return {'image':(data,'sample.png')}
    def test_routes(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/deteccion').status_code,302)
    def test_invalid(self):
        self.assertEqual(self.client.post('/analyze').status_code,400)
    def test_both_models(self):
        cnn={'class':'stop_violation','label':'Saltarse la señal de Stop','confidence':38.39,'margin':10.97,'is_unknown':False,'evaluated':True,'probabilities':{},'filter_source':'YOLO'}
        boxes=[{'class':'stop sign','label':'Señal de alto','confidence':90.,'box':[5,5,50,50]}]
        with patch('app.detect_objects',return_value=boxes) as yolo, patch('app.classify_scene',return_value=cnn) as classifier:
            response=self.client.post('/analyze',data=self.sample())
            self.assertEqual(response.status_code,200)
            data=response.get_json()
            self.assertEqual(data['assessment']['level'],'uncertain')
            self.assertFalse(data['assessment']['verified_violation'])
            self.assertEqual(data['detections'],boxes)
            yolo.assert_called_once()
            classifier.assert_called_once()
            self.assertTrue(classifier.call_args.kwargs['road_evidence'])
    def test_missing_model(self):
        with patch('app.detect_objects',side_effect=FileNotFoundError('Falta modelo')):
            self.assertEqual(self.client.post('/analyze',data=self.sample()).status_code,503)
