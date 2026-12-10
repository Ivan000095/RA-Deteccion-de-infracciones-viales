import unittest
from PIL import Image, ImageDraw
from traffic_lights import estimate_light_state
from scene_analysis import summarize

class LightTests(unittest.TestCase):
    def sample(self, lamps=()):
        im = Image.new('RGB', (140, 180), (105,110,115))
        d = ImageDraw.Draw(im)
        d.rectangle((50,20,89,139), fill=(22,22,22))
        for y,c in lamps:
            d.ellipse((59,y-10,79,y+10), fill=c)
        return im

    def test_red(self):
        self.assertEqual(estimate_light_state(self.sample([(40,(255,30,25))]), (50,20,90,140))['state'], 'red')
    def test_yellow(self):
        self.assertEqual(estimate_light_state(self.sample([(80,(255,190,0))]), (50,20,90,140))['state'], 'yellow')
    def test_green(self):
        self.assertEqual(estimate_light_state(self.sample([(120,(15,245,60))]), (50,20,90,140))['state'], 'green')
    def test_dark(self):
        self.assertEqual(estimate_light_state(self.sample(), (50,20,90,140))['state'], 'unknown')
    def test_small(self):
        self.assertEqual(estimate_light_state(self.sample(), (50,20,56,27))['state'], 'unknown')
    def test_ambiguous(self):
        self.assertEqual(estimate_light_state(self.sample([(40,(255,30,25)),(120,(15,245,60))]), (50,20,90,140))['state'], 'unknown')
    def test_white_glare(self):
        self.assertEqual(estimate_light_state(self.sample([(40,(250,250,250))]), (50,20,90,140))['state'], 'unknown')
    def test_invalid_box(self):
        self.assertEqual(estimate_light_state(self.sample(), (200,200,220,240))['state'], 'unknown')
    def test_red_with_yellow_glare(self):
        im = self.sample([(40, (255, 30, 25))])
        ImageDraw.Draw(im).ellipse((64, 35, 74, 45), fill=(255, 225, 110))
        self.assertEqual(estimate_light_state(im, (50,20,90,140))['state'], 'red')

    def test_red_and_separate_yellow(self):
        im = self.sample([(40, (255,30,25)), (80, (255,190,0))])
        self.assertEqual(estimate_light_state(im, (50,20,90,140))['state'], 'unknown')

    def test_context(self):
        cnn={'class':'red_light_violation','confidence':82,'margin':70,'is_unknown':False}
        boxes=[{'class':'traffic light','light':{'state':'red'}},{'class':'traffic light','light':{'state':'green'}},{'class':'car'}]
        res=summarize(cnn,boxes)
        self.assertEqual(res['context']['light_states']['red'],1)
        self.assertEqual(res['context']['light_states']['green'],1)
        self.assertFalse(res['verified_violation'])
        self.assertEqual(res['decision'], 'ambiguous_context')
    def test_green_does_not_confirm_red_violation(self):
        cnn={'class':'red_light_violation','confidence':82,'margin':70,'is_unknown':False}
        res=summarize(cnn,[{'class':'car'}, {'class':'traffic light','light':{'state':'green'}}])
        self.assertEqual(res['decision'], 'insufficient_context')
        self.assertIn('No hay respaldo visual rojo',res['evidence'])
        self.assertFalse(res['verified_violation'])
