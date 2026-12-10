"""Piloto Flask local, separado de app.py. Solo inferencia de imagenes.
Ejecutar desde el repositorio con mi_entornito. YOLO usa su propio Python.
"""
import argparse
import atexit
import base64
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

CLASSES = ('crosswalk_violation', 'normal', 'red_light_violation', 'stop_violation')
LABELS = dict(zip(CLASSES, ('Invasion de paso peatonal', 'Trafico normal', 'Semaforo rojo', 'Incumplimiento de STOP')))
FILES = {'MobileNetV2': 'traffic_mobilenetv2.keras', 'EfficientNetV2B2': 'traffic_efficientnetv2b2.keras', 'Ensamble': 'traffic_cnn_v2.keras'}
VEHICLES = {'car', 'motorcycle', 'bus', 'truck'}
OBJECTS = VEHICLES | {'person', 'traffic light', 'stop sign'}
OBJECT_LABELS = {'car':'Automovil','motorcycle':'Motocicleta','bus':'Autobus','truck':'Camion','person':'Peaton','traffic light':'Semaforo','stop sign':'STOP'}
ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 12 * 1024**2
MAX_PIXELS = 24_000_000


def advice(category, score, counts, threshold=.5):
    notes = []
    if score < threshold:
        notes.append('Confianza CNN inferior al umbral orientativo del 50%.')
    if not any(counts.get(v, 0) for v in VEHICLES):
        notes.append('YOLO no detecto vehiculos; esto no demuestra que no existan.')
    if category == 'red_light_violation':
        notes.append('Se requiere verificar color, carril y cruce de la linea de detencion; YOLO COCO no distingue el color del semaforo.')
        if not counts.get('traffic light'):
            notes.append('YOLO no detecto semaforos.')
    elif category == 'stop_violation':
        notes.append('Una fotografia no permite comprobar si el conductor se detuvo previamente.')
        if not counts.get('stop sign'):
            notes.append('YOLO no detecto una senal STOP.')
    elif category == 'crosswalk_violation':
        notes.append('Verificar visualmente las marcas y la obstruccion; YOLO COCO no detecta pasos peatonales como clase propia.')
    else:
        notes.append('Normal es una prediccion, no una garantia de ausencia de infracciones.')
    return notes


def decode_image(raw):
    from PIL import Image, ImageOps
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('Imagen vacia o mayor de 12 MiB.')
    with Image.open(BytesIO(raw)) as im:
        if im.format not in {'JPEG', 'PNG'} or getattr(im, 'n_frames', 1) != 1:
            raise ValueError('Solo se permiten fotografias JPG, JPEG o PNG no animadas.')
        if im.width * im.height > MAX_PIXELS:
            raise ValueError('La imagen supera 24 megapixeles.')
        im.load()
        return ImageOps.exif_transpose(im).convert('RGB')


def worker(weights):
    # Reservar stdout original para el protocolo; los logs se muestran en stderr.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    def send(obj):
        protocol.write(json.dumps(obj, ensure_ascii=True, allow_nan=False) + '\n')
        protocol.flush()
    try:
        import cv2
        from PIL import Image
        import numpy as np
        import torch
        from ultralytics import YOLO
        dev = 0 if torch.cuda.is_available() else 'cpu'
        detector = YOLO(str(weights))
        names = detector.names
        if isinstance(names, list): names = dict(enumerate(names))
        if not OBJECTS <= set(names.values()):
            raise ValueError('Los pesos no contienen las clases COCO requeridas.')
        ids = [i for i, name in names.items() if name in OBJECTS]
        def predict(img):
            return detector.predict(source=img, imgsz=960, conf=.25, classes=ids, device=dev, verbose=False)[0]
        predict(np.zeros((960,960,3), dtype=np.uint8))
        send({'ready':True, 'device': torch.cuda.get_device_name(0) if dev == 0 else 'CPU'})
    except Exception as exc:
        send({'error':str(exc)})
        return
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get('quit'): break
            t = time.perf_counter()
            # PNG lossless from the same RGB input sent to the CNN.
            with Image.open(BytesIO(base64.b64decode(req['image'], validate=True))) as im:
                img = cv2.cvtColor(np.asarray(im.convert('RGB')), cv2.COLOR_RGB2BGR)
            t0 = time.perf_counter()
            result = predict(img)
            coords = result.boxes.xyxy.cpu().tolist()
            cls = result.boxes.cls.cpu().tolist()
            conf = result.boxes.conf.cpu().tolist()
            infer_ms = (time.perf_counter()-t0)*1000
            counts = Counter(names[int(c)] for c in cls)
            annotated = result.plot(labels=True, conf=True)
            ok, encoded = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok: raise RuntimeError('No se pudo codificar la imagen anotada.')
            send({'counts':dict(counts), 'boxes':[dict(name=names[int(c)], confidence=float(s), xyxy=b) for b,c,s in zip(coords,cls,conf)], 'annotated':base64.b64encode(encoded.tobytes()).decode('ascii'), 'inference_ms':infer_ms, 'worker_ms':(time.perf_counter()-t)*1000})
        except Exception as exc:
            send({'error':str(exc)})


class YoloProcess:
    def __init__(self, python, weights):
        self.python, self.weights = python, weights
        self.proc = None
        self.responses = None
        self.device = None
    def close(self):
        p, self.proc = self.proc, None
        if p is not None:
            try:
                if p.poll() is None:
                    p.terminate()
                    try: p.wait(timeout=5)
                    except subprocess.TimeoutExpired: p.kill(); p.wait()
            finally:
                if p.stdin: p.stdin.close()
                if p.stdout: p.stdout.close()
    def _read(self, timeout):
        try: data = self.responses.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise RuntimeError('YOLO no respondio dentro del limite de 180 segundos.')
        if data is None:
            self.close(); raise RuntimeError('El proceso YOLO termino inesperadamente. Revisa la terminal.')
        if 'error' in data: raise RuntimeError('YOLO: '+data['error'])
        return data
    def start(self):
        if self.proc is not None and self.proc.poll() is None: return
        self.close()
        self.responses = queue.Queue()
        p = subprocess.Popen([str(self.python), '-u', str(Path(__file__).resolve()), '--worker', '--weights', str(self.weights)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1, env={k:v for k,v in os.environ.items() if k != 'CUDA_VISIBLE_DEVICES'})
        self.proc = p
        q = self.responses
        def reader():
            try:
                for line in p.stdout:
                    try: q.put(json.loads(line))
                    except json.JSONDecodeError: print('YOLO stdout:', line.rstrip(), file=sys.stderr)
            finally: q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            ready = self._read(180)
            if not ready.get('ready'): raise RuntimeError('Inicio YOLO inesperado.')
            self.device = ready['device']
        except Exception:
            self.close(); raise
    def run(self, image):
        self.start()
        buffer = BytesIO(); image.save(buffer, format='PNG', compress_level=1)
        try:
            self.proc.stdin.write(json.dumps({'image':base64.b64encode(buffer.getvalue()).decode('ascii')})+'\n'); self.proc.stdin.flush()
        except (OSError, ValueError):
            self.close(); raise RuntimeError('No se pudo enviar la imagen a YOLO.')
        return self._read(180)


HTML = '''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Prueba CNN + YOLO</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;background:#101827;color:#e7edf7;margin:0}main{max-width:1100px;margin:auto;padding:28px}h1{font-size:27px;margin-bottom:3px}h2{font-size:20px;margin-top:0}p{margin:8px 0}.muted{color:#b9c5d6}section{background:#1a2536;border:1px solid #35465d;border-radius:12px;padding:20px;margin-top:18px}form{display:flex;gap:12px;align-items:end;flex-wrap:wrap}label{display:grid;gap:6px}input,select,button{font:inherit;color:inherit;background:#26364b;border:1px solid #52647e;padding:9px;border-radius:7px;max-width:100%}button{background:#3474bb;cursor:pointer}img{max-width:100%;max-height:640px;object-fit:contain;border-radius:8px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:8px;border-bottom:1px solid #35465d}meter{width:100%}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid section{min-width:0}.warn{color:#ffce87}.error{border-color:#e47a7a;color:#ffb9b9}@media(max-width:750px){.grid{grid-template-columns:1fr}main{padding:14px}}
</style></head><body><main><h1>Prueba local | CNN + YOLO</h1><p class="muted">Prototipo separado de la aplicacion principal. Solo fotografias; ninguna infraccion se confirma automaticamente.</p>
<section><form method="post" enctype="multipart/form-data"><label>Fotografia<input type="file" name="image" accept=".jpg,.jpeg,.png" required></label><label>Modelo CNN<select name="model">{% for m in models %}<option {% if m == selected %}selected{% endif %}>{{m}}</option>{% endfor %}</select></label><button type="submit">Analizar imagen</button></form><p class="muted">JPG o PNG, hasta 12 MiB. No se guardan fotografias en disco.</p></section>
{% if error %}<section class="error">{{error}}</section>{% endif %}
{% if result %}<div class="grid"><section><h2>Prediccion CNN: {{result.model}}</h2><h3>{{result.prediction}}</h3><p>Probabilidad del modelo: <strong>{{'%.2f'|format(result.confidence*100)}}%</strong></p><p class="warn">{{result.status}}</p><table><tr><th>Categoria</th><th>Probabilidad</th></tr>{% for label,p in result.probs %}<tr><td>{{label}}</td><td>{{'%.2f'|format(p*100)}}%<meter min="0" max="1" value="{{p}}"></meter></td></tr>{% endfor %}</table><p class="muted">Probabilidades no calibradas; no equivalen a certeza de una infraccion.</p></section>
<section><h2>Contexto YOLO</h2><p class="muted">{{result.device}}</p>{% for name,n in result.counts %}<p>{{name}}: <strong>{{n}}</strong></p>{% else %}<p>Sin detecciones de las clases seleccionadas.</p>{% endfor %}<h3>Observaciones</h3>{% for note in result.notes %}<p>• {{note}}</p>{% endfor %}<p class="muted">Estas observaciones no cambian la prediccion de la CNN.</p></section></div>
<section><h2>Imagen anotada por YOLO</h2><img src="data:image/jpeg;base64,{{result.annotated}}" alt="Fotografia con detecciones de YOLO"></section>
<section><h2>Tiempos medidos</h2><table><tr><td>Preparacion de imagen</td><td>{{'%.1f'|format(result.prep_ms)}} ms</td></tr><tr><td>Carga y calentamiento CNN (solo si era necesario)</td><td>{{'%.1f'|format(result.load_ms)}} ms</td></tr><tr><td>Inferencia CNN CPU</td><td>{{'%.1f'|format(result.cnn_ms)}} ms</td></tr><tr><td>YOLO (llamada y extraccion de cajas)</td><td>{{'%.1f'|format(result.yolo_ms)}} ms</td></tr><tr><td>YOLO total (incluye comunicacion y anotacion)</td><td>{{'%.1f'|format(result.yolo_total_ms)}} ms</td></tr><tr><td>Total de analisis en servidor</td><td>{{'%.1f'|format(result.total_ms)}} ms</td></tr></table><p class="muted">El total no incluye transferencia HTTP ni renderizado del navegador. YOLO se precalienta al iniciar el servidor.</p></section>{% endif %}</main></body></html>'''


def create_app(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from flask import Flask, request, render_template_string
    import numpy as np
    import tensorflow as tf
    from PIL import Image, UnidentifiedImageError
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = MAX_BYTES + 1024**2
    models = {}
    lock = threading.Lock()
    yolo = YoloProcess(args.yolo_python, args.weights)
    def load(name):
        if name in models: return models[name], 0.
        t = time.perf_counter()
        m = tf.keras.models.load_model(args.models/FILES[name], compile=False)
        if m.input_shape != (None,260,260,3) or m.output_shape != (None,4):
            raise ValueError(f'Formato de modelo incompatible: {m.input_shape}, {m.output_shape}')
        @tf.function(input_signature=[tf.TensorSpec((1,260,260,3),tf.float32)],jit_compile=False)
        def infer(x): return m(x,training=False)
        for _ in range(2): infer(tf.zeros((1,260,260,3),tf.float32)).numpy()
        models[name] = infer
        return infer,(time.perf_counter()-t)*1000
    print('Cargando y calentando MobileNetV2 en CPU...',flush=True)
    load('MobileNetV2')
    print('Iniciando YOLO en el entorno independiente...',flush=True)
    yolo.start(); atexit.register(yolo.close)
    print('YOLO listo:',yolo.device,flush=True)
    @app.errorhandler(413)
    def too_large(_): return render_template_string(HTML, models=FILES, selected='MobileNetV2', error='Archivo demasiado grande.', result=None),413
    @app.route('/',methods=['GET','POST'])
    def index():
        name='MobileNetV2'; result=None; error=None; code=200
        if request.method=='POST':
            try:
                name=request.form.get('model','MobileNetV2')
                if name not in FILES: raise ValueError('Modelo no reconocido.')
                upload=request.files.get('image')
                if upload is None: raise ValueError('Selecciona una fotografia.')
                raw=upload.stream.read(MAX_BYTES+1)
                with lock:
                    start=time.perf_counter(); image=decode_image(raw)
                    x=tf.convert_to_tensor(np.asarray(image.resize((260,260),Image.Resampling.LANCZOS),dtype=np.float32)[None])
                    prep_ms=(time.perf_counter()-start)*1000
                    infer,load_ms=load(name)
                    t=time.perf_counter(); p=np.asarray(infer(x).numpy()[0],dtype=float); cnn_ms=(time.perf_counter()-t)*1000
                    if p.shape!=(4,) or not np.isfinite(p).all() or not np.isclose(p.sum(),1,atol=1e-4) or np.any(p<0): raise RuntimeError('Salida CNN invalida.')
                    t=time.perf_counter(); detection=yolo.run(image); yolo_total_ms=(time.perf_counter()-t)*1000
                    j=int(p.argmax()); category=CLASSES[j]; score=float(p[j]); counts=detection['counts']
                    status='Evidencia insuficiente para una clasificacion segura' if score<.5 else ('Prediccion de trafico normal, no confirmada' if category=='normal' else 'Posible infraccion; requiere revision visual')
                    result=dict(model=name,prediction=LABELS[category],confidence=score,status=status,probs=[(LABELS[c],float(s)) for c,s in zip(CLASSES,p)],device=yolo.device,counts=[(OBJECT_LABELS.get(k,k),v) for k,v in sorted(counts.items())],notes=advice(category,score,counts),annotated=detection['annotated'],prep_ms=prep_ms,load_ms=load_ms,cnn_ms=cnn_ms,yolo_ms=detection['inference_ms'],yolo_total_ms=yolo_total_ms,total_ms=(time.perf_counter()-start)*1000)
                    print(f"{name} | {category} | {score:.4f} | CNN {cnn_ms:.1f} ms | YOLO {detection['inference_ms']:.1f} ms | total {result['total_ms']:.1f} ms",flush=True)
            except (ValueError,UnidentifiedImageError,Image.DecompressionBombError) as exc: error=str(exc); code=400
            except Exception as exc: app.logger.exception('Error de inferencia');error='Error de procesamiento: '+str(exc);code=500
        return render_template_string(HTML,models=FILES,selected=name,result=result,error=error),code
    return app,yolo


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--weights',type=Path,default=Path.home()/'rf/yolo/yolo11n.pt')
    p.add_argument('--models',type=Path,default=ROOT/'training/results/comparativa_v2/models')
    p.add_argument('--yolo-python',type=Path,default=ROOT.parent/'entorno_yolo/Scripts/python.exe')
    p.add_argument('--port',type=int,default=5051)
    a=p.parse_args()
    if a.worker: worker(a.weights); return
    for path in [a.weights,a.yolo_python,*[a.models/f for f in FILES.values()]]:
        if not path.is_file(): p.error(f'No existe: {path}')
    app,yolo=create_app(a)
    try: app.run(host='127.0.0.1',port=a.port,debug=False,use_reloader=False,threaded=False)
    finally: yolo.close()

if __name__=='__main__': main()
