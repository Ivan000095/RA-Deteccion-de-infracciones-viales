"""Auditoria experimental CNN + YOLO + HSV. No entrena ni modifica app.py.
Ejecutar desde RA-Infracciones-V2 con entorno_yolo activo.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

CLASES = ('crosswalk_violation', 'normal', 'red_light_violation', 'stop_violation')
VEHICULOS = {'car', 'motorcycle', 'bus', 'truck'}
OBJETOS = VEHICULOS | {'person', 'traffic light', 'stop sign'}
INSUF = 'evidencia_insuficiente'


def estado_luz(roi):
    """Estimacion conservadora por color, no determina carril ni derecho de paso."""
    if roi.size == 0 or min(roi.shape[:2]) < 8:
        return 'indeterminado', {}, 'recorte demasiado pequeno'
    # Trabajar con pixeles originales: ampliar no aporta informacion.
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    rangos = {
        'rojo': [((0, 95, 150), (10, 255, 255)), ((170, 95, 150), (179, 255, 255))],
        'amarillo': [((15, 95, 150), (35, 255, 255))],
        'verde': [((40, 85, 145), (100, 255, 255))],
    }
    area = roi.shape[0] * roi.shape[1]
    scores = {}
    for color, limits in rangos.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in limits:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # La componente mas grande evita contar pixeles dispersos.
        scores[color] = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    order = sorted(scores, key=scores.get, reverse=True)
    top, second = order[:2]
    if scores[top] < max(4, 0.005 * area):
        return 'indeterminado', scores, 'sin componente luminosa suficiente'
    if scores[top] > 0.35 * area:
        return 'indeterminado', scores, 'mancha de color demasiado extensa'
    if scores[top] < 1.8 * max(1, scores[second]):
        return 'indeterminado', scores, 'colores ambiguos'
    return top, scores, 'color HSV candidato, no confirmado'


def decision_base(pred, conf, counts, threshold):
    if conf < threshold:
        return INSUF
    if not any(counts[v] for v in VEHICULOS):
        return INSUF
    if pred == 'red_light_violation' and not counts['traffic light']:
        return INSUF
    if pred == 'stop_violation' and not counts['stop sign']:
        return INSUF
    return pred


def decision_color(pred, conf, counts, lights, threshold):
    base = decision_base(pred, conf, counts, threshold)
    if base == INSUF:
        return base, 'regla de confianza o contexto previo'
    if pred == 'red_light_violation':
        if 'rojo' not in lights:
            return INSUF, 'sin rojo estimado; no demuestra ausencia de infraccion'
        return pred, 'rojo candidato y vehiculo; carril y cruce NO verificados'
    if pred == 'stop_violation':
        return pred, 'STOP y vehiculo; detencion previa NO verificable'
    if pred == 'crosswalk_violation':
        return pred, 'vehiculo; marcas y ocupacion NO verificadas'
    return pred, 'prediccion normal; no garantiza cumplimiento'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def resumen(rows, field):
    n = len(rows)
    hits = sum(r[field] == r['etiqueta_provisional'] for r in rows)
    abst = sum(r[field] == INSUF for r in rows)
    normals = [r for r in rows if r['etiqueta_provisional'] == 'normal']
    return dict(total=n, aciertos=hits, errores=n-hits-abst, abstenciones=abst,
                cobertura=round((n-abst)/n,4), concordancia_total=round(hits/n,4),
                concordancia_aceptadas=round(hits/(n-abst),4) if n>abst else '',
                falsas_alertas_normal=sum(r[field] not in ('normal',INSUF) for r in normals),
                normales_correctas=sum(r[field]=='normal' for r in normals))


def main(a):
    import torch
    from ultralytics import YOLO
    with (a.run/'predicciones_externas_windows.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows: raise ValueError('Sin predicciones')
    keys = {}
    seen = set()
    for r in rows:
        c,n = r['etiqueta_provisional'],r['archivo']
        if c not in CLASES or r['prediccion'] not in CLASES or Path(n).name != n:
            raise ValueError(f'Fila inesperada: {r}')
        if (r['modelo'],c,n) in seen or not 0 <= float(r['confianza']) <= 1:
            raise ValueError(f'Fila duplicada o confianza invalida: {r}')
        seen.add((r['modelo'],c,n))
        p=a.externas/c/n
        if not p.is_file(): raise FileNotFoundError(p)
        keys[(c,n)] = p
    if not a.weights.is_file(): raise FileNotFoundError(a.weights)
    out=a.run/'validacion_contexto_v2'; out.mkdir(parents=True,exist_ok=True)
    device=0 if torch.cuda.is_available() else 'cpu'
    detector=YOLO(str(a.weights)); names=detector.names
    if isinstance(names,list): names=dict(enumerate(names))
    if not OBJETOS <= set(names.values()): raise ValueError('Pesos sin las clases COCO requeridas')
    ids=[i for i,n in names.items() if n in OBJETOS]
    cache={}; detrows=[]
    for i,((c,n),p) in enumerate(keys.items(),1):
        with Image.open(p) as im:
            img=cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert('RGB')),cv2.COLOR_RGB2BGR)
        h,w=img.shape[:2]
        r=detector.predict(source=img,imgsz=960,conf=a.conf_yolo,classes=ids,device=device,verbose=False)[0]
        counts=Counter(); lights=[]; boxes=[]; annotated=img.copy()
        for xyxy,cls,confidence in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist()):
            name=names[int(cls)]; counts[name]+=1
            x1,y1,x2,y2=xyxy
            x1=max(0,min(w-1,int(np.floor(x1)))); x2=max(x1+1,min(w,int(np.ceil(x2))))
            y1=max(0,min(h-1,int(np.floor(y1)))); y2=max(y1+1,min(h,int(np.ceil(y2))))
            color=''; scores={}; note=''; paint=(180,140,20)
            if name=='traffic light':
                color,scores,note=estado_luz(img[y1:y2,x1:x2]); lights.append(color)
                paint={'rojo':(0,0,255),'verde':(0,180,0),'amarillo':(0,210,255),'indeterminado':(140,140,140)}[color]
                crops=out/'recortes_semaforos'; crops.mkdir(exist_ok=True)
                crop=img[y1:y2,x1:x2]
                ok,encoded=cv2.imencode('.png',crop)
                if ok: encoded.tofile(str(crops/f'{i:02d}_luz_{len(lights):02d}_{color}.png'))
            elif name=='stop sign': paint=(0,110,255)
            elif name=='person': paint=(210,150,220)
            box=dict(imagen_id=i,categoria=c,archivo=n,objeto=name,confianza=round(confidence,5),
                     x1=x1,y1=y1,x2=x2,y2=y2,ancho_imagen=w,alto_imagen=h,
                     centro_inferior_x=round((x1+x2)/2,2),centro_inferior_y=y2,
                     color_estimado=color,pixeles_color=json.dumps(scores),observacion=note)
            detrows.append(box); boxes.append(box)
            thick=max(1,round(w/800)); cv2.rectangle(annotated,(x1,y1),(x2-1,y2-1),paint,thick)
            text=name+(' '+color if color else '')
            cv2.putText(annotated,text,(x1,max(12,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,max(.35,w/2200),paint,thick,cv2.LINE_AA)
            if name in VEHICULOS: cv2.circle(annotated,(int((x1+x2)/2),min(h-1,y2)),max(2,thick+1),paint,-1)
        folder=out/'imagenes_anotadas'/c; folder.mkdir(parents=True,exist_ok=True)
        ok,encoded=cv2.imencode('.jpg',annotated,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok: raise RuntimeError(f'No se pudo codificar {p}')
        encoded.tofile(str(folder/f'{i:02d}.jpg'))
        cache[(c,n)]=(i,counts,lights)
        print(f'[{i}/{len(keys)}] {c}/{n}: luces={lights}, vehiculos={sum(counts[v] for v in VEHICULOS)}',flush=True)
    details=[]
    for r in rows:
        i,counts,lights=cache[(r['etiqueta_provisional'],r['archivo'])]
        pred=r['prediccion']; conf=float(r['confianza'])
        new,note=decision_color(pred,conf,counts,lights,a.conf_cnn)
        details.append(dict(imagen_id=i,modelo=r['modelo'],archivo=r['archivo'],etiqueta_provisional=r['etiqueta_provisional'],
                            prediccion=pred,confianza=conf,solo_umbral=pred if conf>=a.conf_cnn else INSUF,
                            filtro_previo=decision_base(pred,conf,counts,a.conf_cnn),filtro_color=new,
                            luces=';'.join(lights),motivo=note))
    groups=defaultdict(list)
    for r in details: groups[r['modelo']].append(r)
    totals=[dict(modelo=m,estrategia=f,**resumen(rs,f)) for m,rs in groups.items() for f in ('prediccion','solo_umbral','filtro_previo','filtro_color')]
    write_csv(out/'comparacion.csv',totals);write_csv(out/'predicciones_contexto.csv',details)
    if detrows: write_csv(out/'detecciones.csv',detrows)
    (out/'config.json').write_text(json.dumps(dict(conf_cnn=a.conf_cnn,conf_yolo=a.conf_yolo,imgsz=960,device=str(device),weights=str(a.weights),limitaciones='HSV heuristico; no verifica carril, linea de detencion ni paso peatonal; muestra historica exploratoria'),indent=2),encoding='utf-8')
    print('\n--- COMPARACION EXPLORATORIA ---')
    for r in totals:
        print(f"{r['modelo']:17s} {r['estrategia']:14s} aciertos={r['aciertos']}/{r['total']} errores={r['errores']} abst={r['abstenciones']} falsas_alertas={r['falsas_alertas_normal']} normales_correctas={r['normales_correctas']}")
    print('Resultados:',out.resolve())
    print('Una abstencion no cuenta como acierto. No se confirma ninguna infraccion.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('training/results/comparativa_v2'))
    p.add_argument('--externas',type=Path,default=Path('training/data/external_test'))
    p.add_argument('--weights',type=Path,default=Path.home()/'rf/yolo/yolo11n.pt')
    p.add_argument('--conf-cnn',type=float,default=.5)
    p.add_argument('--conf-yolo',type=float,default=.25)
    a=p.parse_args()
    if not (0<=a.conf_cnn<=1 and 0<a.conf_yolo<=1): p.error('Umbrales invalidos')
    main(a)
