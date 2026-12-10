import unittest
from scene_analysis import summarize

class SceneTests(unittest.TestCase):
    def test_weak_prediction(self):
        result=summarize(dict(confidence=30.84,margin=.65,**{'class':'stop_violation'},is_unknown=False),[{'class':'stop sign'}])
        self.assertEqual(result['level'],'uncertain')
        self.assertFalse(result['verified_violation'])
        self.assertEqual(result['context']['stop_signs'],1)
    def test_strong_prediction_never_confirms(self):
        result=summarize(dict(confidence=95,margin=90,**{'class':'red_light_violation'},is_unknown=False),[{'class':'traffic light'},{'class':'car'}])
        self.assertEqual(result['level'],'review')
        self.assertFalse(result['verified_violation'])
        self.assertEqual(result['context']['vehicles'],1)
    def test_normal(self):
        result=summarize(dict(confidence=80,margin=60,**{'class':'normal'},is_unknown=False),[])
        self.assertEqual(result['level'],'informative')
        self.assertFalse(result['verified_violation'])
    def test_unknown(self):
        result=summarize(dict(confidence=0,margin=0,**{'class':'unknown'},is_unknown=True),[])
        self.assertEqual(result['level'],'uncertain')
    def test_crosswalk_limit(self):
        result=summarize(dict(confidence=80,margin=65,**{'class':'crosswalk_violation'},is_unknown=False),[])
        self.assertIn('no reconoce el paso peatonal',result['evidence'])
