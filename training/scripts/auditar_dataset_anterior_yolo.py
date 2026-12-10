"""Auditoria YOLO del dataset anterior recuperado. Prioriza contexto; no confirma infracciones."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

REVIEW = Path(__file__).resolve().parents[1] / 'data' / 'review'
EXT = {'.jpg','.jpeg','.png'}
VEHICLES = {'car','motorcycle','bus','truck','bicycle'}
TARGET = VEHICLES | {'person','traffic light','stop sign'}


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def collect(root):
    base = root / 'dataset_anterior'
    manifest = base / 'manifest.csv'
    if not manifest.is_file():
        raise SystemExit('Falta el manifiesto: '+str(manifest))
    items = []
    seen = set()
    categories = {'crosswalk_violation','normal','red_light_violation','stop_violation'}
    for row in read_csv(manifest):
        cat = row['categoria_anterior']
        path = (base / row['ruta_candidata']).resolve()
        if cat not in categories or not path.is_relative_to(base.resolve()) or path.suffix.lower() not in EXT:
            raise ValueError('Registro inesperado: '+str(row))
        if path in seen:
            raise ValueError('Ruta duplicada en manifiesto: '+str(path))
        seen.add(path)
        items.append(dict(path=path, fuente='DatasetAnterior', categoria=cat,
            video='', fotograma='', detalle='Etiqueta anterior no verificada',
            particion_anterior=row['particion_anterior'], sha256=row['sha256'],
            rutas_originales=row['rutas_originales']))
    print('Archivos del manifiesto:',len(items),'| Por clase:',dict(Counter(i['categoria'] for i in items)))
    return items


def priority(item, detections):
    # Heuristics for ranking context, never for assigning violation labels.
    motor = {'car','motorcycle','bus','truck'}
    vehicles = [d for d in detections if d['clase'] in motor and d['confianza'] >= .30 and d['area_relativa'] >= .0015]
    people = [d for d in detections if d['clase']=='person' and d['confianza'] >= .30]
    signs = [d for d in detections if d['clase'] in {'traffic light','stop sign'} and d['confianza'] >= .25]
    cat = item['categoria']
    if cat in ('stop_violation','red_light_violation'):
        target = 'stop sign' if cat=='stop_violation' else 'traffic light'
        relevant = [d for d in signs if d['clase']==target]
        if relevant and not vehicles:
            return 'baja','senal_sin_vehiculo_detectado; posible senal aislada o camara a bordo'
        if relevant and vehicles:
            if max(d['area_relativa'] for d in relevant) >= .25:
                return 'media','senal_dominante; comprobar contexto vial'
            return 'alta','senal_y_vehiculo; falta evidencia del evento'
        if vehicles:
            return 'media','vehiculo_sin_senal_objetivo; posible deteccion omitida'
        return 'baja','sin_senal_objetivo_ni_vehiculo_detectado'
    if cat=='crosswalk_violation':
        if vehicles and people:
            return 'alta','vehiculo_y_peaton; comprobar paso y obstruccion'
        if vehicles:
            return 'media','vehiculo_detectado; COCO no reconoce pasos peatonales'
        return 'baja','sin_vehiculo_motorizado_detectado'
    if vehicles and (signs or people):
        return 'alta','vehiculo_y_contexto; comprobar cumplimiento'
    if vehicles or signs or people:
        return 'media','contexto_parcial; comprobar escena'
    return 'baja','sin_contexto_detectado; no descartar automaticamente'


def csv_write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)


def sample_sheets(out, rows):
    from PIL import Image, ImageDraw, ImageOps
    import random
    rng = random.Random(42)
    samples = []
    for cat in sorted({r['categoria'] for r in rows}):
        sheet = Image.new('RGB',(1500, 1380),'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((15,10),cat+' | Muestra de auditoria, no etiquetas finales',fill='black')
        for col,pri in enumerate(('alta','media','baja')):
            group = [r for r in rows if r['categoria']==cat and r['prioridad']==pri]
            draw.text((col*500+15,40),f'{pri.upper()} | {len(group)} candidatas',fill='black')
            chosen = rng.sample(group,min(len(group),6))
            for j,r in enumerate(chosen):
                x=col*500+10+(j%2)*245
                y=75+(j//2)*420
                try:
                    with Image.open(REVIEW/r['ruta_relativa']) as im:
                        photo=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(230,310))
                        sheet.paste(photo,(x,y))
                except Exception:
                    draw.text((x,y),'Error de lectura',fill='black')
                ident=Path(r['ruta_relativa']).name
                draw.text((x,y+315),ident[:35],fill='black')
                draw.text((x,y+330),ident[35:70],fill='black')
                draw.text((x,y+350),f"V:{r['vehiculos']} P:{r['peatones']} S:{r['semaforos']} STOP:{r['stop']}",fill='black')
                samples.append(dict(categoria=cat,prioridad=pri,ruta_relativa=r['ruta_relativa'],motivo=r['motivo']))
        sheet.save(out/f'muestra_{cat}.jpg',quality=88)
    csv_write(out/'muestras.csv',samples,['categoria','prioridad','ruta_relativa','motivo'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limite',type=int,default=0,help='Prueba por fuente/categoria: maximo N imagenes por grupo')
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--imgsz',type=int,default=960)
    args=parser.parse_args()
    if args.batch<1 or args.limite<0 or args.imgsz<320: parser.error('Parametros invalidos')
    from PIL import Image, ImageOps
    import torch
    from ultralytics import YOLO
    from tqdm import tqdm
    if not torch.cuda.is_available(): raise SystemExit('CUDA no disponible. Activa entorno_yolo y verifica PyTorch.')
    weights=Path.home()/'rf/yolo/yolo11n.pt'
    if not weights.is_file(): raise SystemExit('No se encuentran los pesos: '+str(weights))
    items=collect(REVIEW)
    print('Inventario completo:',len(items),dict(Counter(i['fuente'] for i in items)))
    if args.limite:
        by=defaultdict(list)
        for i in items: by[(i['fuente'],i['categoria'])].append(i)
        items=[i for group in by.values() for i in group[:args.limite]]
    model=YOLO(str(weights))
    ids=[int(k) for k,v in model.names.items() if v in TARGET]
    if not ids or not TARGET.issubset(set(model.names.values())): raise SystemExit('El modelo no contiene las clases COCO esperadas.')
    out=REVIEW/('auditoria_anterior_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('GPU:',torch.cuda.get_device_name(0),'| Imagenes:',len(items),'| imgsz:',args.imgsz,'| batch:',args.batch)
    rows=[]
    def record(i,dets,error=''):
        counts=Counter(d['clase'] for d in dets)
        pri,reason=('error','No se pudo procesar') if error else priority(i,dets)
        rows.append(dict(fuente=i['fuente'],categoria=i['categoria'],video=i['video'],fotograma=i['fotograma'],detalle=i['detalle'],particion_anterior=i['particion_anterior'],sha256=i['sha256'],rutas_originales=i['rutas_originales'],ruta_relativa=i['path'].relative_to(REVIEW.resolve()).as_posix(),prioridad=pri,motivo=reason,vehiculos=sum(counts[v] for v in VEHICLES),peatones=counts['person'],semaforos=counts['traffic light'],stop=counts['stop sign'],detecciones_json=json.dumps(dets,ensure_ascii=False),error=error))
    def predict(group):
        ready=[];ims=[]
        for i in group:
            try:
                with Image.open(i['path']) as im:
                    ims.append(ImageOps.exif_transpose(im).convert('RGB'))
                ready.append(i)
            except Exception as e: record(i,[],str(e))
        if not ready: return
        try:
            results=model.predict(source=ims,device=0,imgsz=args.imgsz,conf=.20,classes=ids,verbose=False,save=False,stream=False)
            if len(results)!=len(ready): raise RuntimeError('Numero de resultados incorrecto')
            parsed=[]
            for r in results:
                h,w=r.orig_shape; dets=[]
                for xy,conf,cls in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):
                    x1,y1,x2,y2=xy
                    dets.append(dict(clase=r.names[int(cls)],confianza=round(conf,4),area_relativa=round(max(0,x2-x1)*max(0,y2-y1)/(w*h),6),xyxy=[round(v,1) for v in xy]))
                parsed.append(dets)
            for i,dets in zip(ready,parsed): record(i,dets)
        except Exception as e:
            if len(ready)>1:
                torch.cuda.empty_cache()
                for i in ready: predict([i])
            else: record(ready[0],[],str(e))
        finally:
            for im in ims: im.close()
    for start in tqdm(range(0,len(items),args.batch),desc='YOLO lotes'):
        predict(items[start:start+args.batch])
    fields=['fuente','categoria','video','fotograma','detalle','particion_anterior','sha256','rutas_originales','ruta_relativa','prioridad','motivo','vehiculos','peatones','semaforos','stop','detecciones_json','error']
    csv_write(out/'reporte_yolo.csv',rows,fields)
    stats=defaultdict(Counter)
    for r in rows: stats[(r['fuente'],r['categoria'])][r['prioridad']]+=1
    summary=[dict(fuente=f,categoria=c,alta=n['alta'],media=n['media'],baja=n['baja'],error=n['error'],total=sum(n.values())) for (f,c),n in sorted(stats.items())]
    csv_write(out/'resumen_yolo.csv',summary,['fuente','categoria','alta','media','baja','error','total'])
    sample_sheets(out,rows)
    print('\n--- RESULTADOS YOLO ---')
    for r in summary: print(f"{r['fuente']} | {r['categoria']}: alta {r['alta']} | media {r['media']} | baja {r['baja']} | errores {r['error']}")
    print('Total:',len(rows),'| Prioridades:',dict(Counter(r['prioridad'] for r in rows)))
    print('Resultados:',out)
    print('No se modificaron imagenes ni se asignaron etiquetas finales.')
    if any(r['error'] for r in rows): print('ATENCION: revisar columna error antes de continuar.')

if __name__=='__main__': main()
