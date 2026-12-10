"""Benchmark local CPU de modelos Keras: mismas entradas, calentamiento, mediana y p95.
Ejecutar con mi_entornito (TensorFlow), no entorno_yolo.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse,json,time,zipfile,io
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import pandas as pd

CLASSES=['crosswalk_violation','normal','red_light_violation','stop_violation']
FILES={'MobileNetV2':'traffic_mobilenetv2.keras','EfficientNetV2B2':'traffic_efficientnetv2b2.keras','Ensamble':'traffic_cnn_v2.keras'}

def prep(f):
    with Image.open(f) as im:return tf.convert_to_tensor(np.asarray(im.convert('RGB').resize((260,260),Image.Resampling.LANCZOS),dtype=np.float32)[None])
def timed(call,x):
    t=time.perf_counter();v=call(x);v=v.numpy() if hasattr(v,'numpy') else v;return (time.perf_counter()-t)*1000,v

def main(a):
    assert not tf.config.list_physical_devices('GPU'), 'El benchmark debe ejecutarse en CPU'
    names=json.loads((a.run/'benchmark_images.json').read_text())
    with zipfile.ZipFile(a.dataset) as z:inputs=[prep(io.BytesIO(z.read(n))) for n in names]
    assert inputs,'No hay entradas de benchmark'
    paths={k:a.run/'models'/v for k,v in FILES.items()}
    if a.anterior:paths['Ensamble anterior']=a.anterior
    rows=[];external=[]
    for name,path in paths.items():
        tf.keras.backend.clear_session();t=time.perf_counter();m=tf.keras.models.load_model(path,compile=False);load=(time.perf_counter()-t)*1000
        if m.input_shape!=(None,260,260,3) or m.output_shape!=(None,4):raise ValueError(f'{name}: formato incompatible {m.input_shape} {m.output_shape}')
        @tf.function(input_signature=[tf.TensorSpec((1,260,260,3),tf.float32)],jit_compile=False)
        def direct(x):return m(x,training=False)
        def predict(x):return m.predict(x,verbose=0)
        for method,call in [('tf.function',direct),('predict',predict)]:
            cold,v=timed(call,inputs[0]);assert np.isfinite(v).all()
            for _ in range(5):timed(call,inputs[0])
            times=[timed(call,x)[0] for x in inputs]
            row=dict(modelo=name,dispositivo='Windows CPU',metodo=method,n=len(times),carga_ms=load,primera_ms=cold,media_ms=np.mean(times),mediana_ms=np.median(times),p95_ms=np.percentile(times,95),peso_MiB=path.stat().st_size/2**20,parametros=m.count_params())
            rows.append(row);print(row,flush=True)
        if a.externas:
            for i,c in enumerate(CLASSES):
                for p in sorted((a.externas/c).glob('*')):
                    if p.suffix.lower() not in {'.jpg','.jpeg','.png'}:continue
                    v=direct(prep(p)).numpy()[0];j=int(v.argmax())
                    external.append(dict(modelo=name,archivo=p.name,etiqueta_provisional=c,prediccion=CLASSES[j],confianza=float(v[j]),correcta=int(i==j)))
        del direct,predict,m
    pd.DataFrame(rows).to_csv(a.run/'benchmark_windows_cpu.csv',index=False)
    if external:
        df=pd.DataFrame(external);df.to_csv(a.run/'predicciones_externas_windows.csv',index=False); print('Concordancia con etiquetas externas historicas (no prueba ciega):');print(df.groupby('modelo').correcta.agg(['count','mean']))
    print('TensorFlow:',tf.__version__,'Resultados:',a.run)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--anterior',type=Path);p.add_argument('--externas',type=Path);main(p.parse_args())
