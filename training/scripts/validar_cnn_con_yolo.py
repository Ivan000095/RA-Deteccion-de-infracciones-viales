"""Prueba exploratoria de reglas CNN + YOLO sobre predicciones externas ya guardadas.
Ejecutar con entorno_yolo. No entrena, no importa TensorFlow, no cambia app.py.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

CLASES = ('crosswalk_violation', 'normal', 'red_light_violation', 'stop_violation')
VEHICULOS = {'car', 'motorcycle', 'bus', 'truck'}
OBJETOS = VEHICULOS | {'person', 'traffic light', 'stop sign'}
INSUF = 'evidencia_insuficiente'


def decidir(pred, confianza, detecciones, umbral):
    """Filtro de contexto: nunca afirma que una infraccion esta confirmada."""
    if pred not in CLASES:
        raise ValueError(f'Categoria desconocida: {pred}')
    if confianza < umbral:
        return INSUF, 'Confianza CNN inferior al umbral', 'insuficiente'
    if not any(detecciones.get(v, 0) for v in VEHICULOS):
        return INSUF, 'Sin vehiculo detectado; no implica ausencia real', 'insuficiente'
    if pred == 'red_light_violation':
        if not detecciones.get('traffic light', 0):
            return INSUF, 'Sin semaforo detectado', 'insuficiente'
        return pred, 'Vehiculo y semaforo visibles; color/carril/cruce sin verificar', 'contexto_parcial'
    if pred == 'stop_violation':
        if not detecciones.get('stop sign', 0):
            return INSUF, 'Sin STOP detectado', 'insuficiente'
        return pred, 'Vehiculo y STOP visibles; detencion previa no verificable', 'contexto_parcial'
    if pred == 'crosswalk_violation':
        # COCO no contiene una clase de marcas de paso peatonal.
        return pred, 'Vehiculo visible; paso peatonal y obstruccion sin verificar', 'contexto_parcial'
    return pred, 'Vehiculo visible; normal es una prediccion, no una garantia', 'contexto_parcial'


def guardar_csv(path, rows):
    if not rows:
        raise ValueError(f'No hay filas para {path.name}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def resumen(rows):
    n = len(rows)
    aceptadas = [r for r in rows if r['resultado_filtrado'] != INSUF]
    normales = [r for r in rows if r['etiqueta_provisional'] == 'normal']
    correctas = sum(r['resultado_filtrado'] == r['etiqueta_provisional'] for r in rows)
    antes = sum(r['prediccion'] == r['etiqueta_provisional'] for r in rows)
    return dict(total=n, aciertos_cnn=antes, aciertos_filtrados=correctas,
                errores_filtrados=len(aceptadas)-correctas, abstenciones=n-len(aceptadas),
                cobertura=round(len(aceptadas)/n,4),
                concordancia_total=round(correctas/n,4),
                concordancia_aceptadas=round(correctas/len(aceptadas),4) if aceptadas else '',
                normales_total=len(normales),
                falsas_alertas_antes=sum(r['prediccion']!='normal' for r in normales),
                falsas_alertas_despues=sum(r['resultado_filtrado'] not in ('normal', INSUF) for r in normales),
                normales_abstencion=sum(r['resultado_filtrado']==INSUF for r in normales),
                normales_correctas=sum(r['resultado_filtrado']=='normal' for r in normales))


def main(a):
    import torch
    from ultralytics import YOLO
    fuente = a.run/'predicciones_externas_windows.csv'
    with fuente.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('CSV de predicciones vacio')
    requeridas = {'modelo','archivo','etiqueta_provisional','prediccion','confianza'}
    if not requeridas <= set(rows[0]):
        raise ValueError(f'Faltan columnas: {requeridas-set(rows[0])}')
    imagenes = {}
    seen = set()
    for r in rows:
        c, nombre = r['etiqueta_provisional'], r['archivo']
        if c not in CLASES or Path(nombre).name != nombre:
            raise ValueError(f'Ruta o categoria inesperada: {c}/{nombre}')
        if (r['modelo'],c,nombre) in seen:
            raise ValueError(f'Prediccion repetida: {r["modelo"]}/{c}/{nombre}')
        seen.add((r['modelo'],c,nombre))
        p = a.externas/c/nombre
        if not p.is_file():
            raise FileNotFoundError(p)
        imagenes[(c,nombre)] = p
        conf = float(r['confianza'])
        if not 0 <= conf <= 1:
            raise ValueError(f'Confianza CNN invalida: {conf}')
    if not a.weights.is_file():
        raise FileNotFoundError(a.weights)
    out = a.run/'validacion_yolo'
    out.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else 'cpu'
    detector = YOLO(str(a.weights))
    nombres = detector.names
    if isinstance(nombres, list):
        nombres = dict(enumerate(nombres))
    if not OBJETOS <= set(nombres.values()):
        raise ValueError('Los pesos no contienen las clases COCO necesarias')
    ids = [i for i,n in nombres.items() if n in OBJETOS]
    cache = {}
    print(f'YOLO: {device} | Imagenes unicas: {len(imagenes)} | Predicciones CNN guardadas: {len(rows)}',flush=True)
    for k,p in imagenes.items():
        result = detector.predict(source=str(p), imgsz=960, conf=a.conf_yolo,
                                  classes=ids, device=device, verbose=False)[0]
        dets = Counter(nombres[int(i)] for i in result.boxes.cls.cpu().tolist())
        cache[k] = dets
        print(f'{k[0]}/{k[1]}: {dict(dets)}',flush=True)
    detalles = []
    for r in rows:
        k = (r['etiqueta_provisional'],r['archivo'])
        dets = cache[k]
        pred, motivo, estado = decidir(r['prediccion'],float(r['confianza']),dets,a.conf_cnn)
        detalles.append(dict(modelo=r['modelo'],archivo=k[1],etiqueta_provisional=k[0],
                             prediccion=r['prediccion'],confianza=r['confianza'],
                             vehiculos=sum(dets.get(v,0) for v in VEHICULOS),
                             semaforos=dets.get('traffic light',0),stop=dets.get('stop sign',0),
                             peatones=dets.get('person',0),resultado_filtrado=pred,
                             estado_contexto=estado,motivo=motivo))
    por_modelo = defaultdict(list)
    for r in detalles: por_modelo[r['modelo']].append(r)
    totales = [dict(modelo=m,**resumen(rs)) for m,rs in por_modelo.items()]
    categorias = [dict(modelo=m,categoria=c,**resumen([r for r in rs if r['etiqueta_provisional']==c]))
                  for m,rs in por_modelo.items() for c in CLASES if any(r['etiqueta_provisional']==c for r in rs)]
    guardar_csv(out/'predicciones_filtradas.csv',detalles)
    guardar_csv(out/'resumen_modelos.csv',totales)
    guardar_csv(out/'resumen_categorias.csv',categorias)
    (out/'config.json').write_text(json.dumps(dict(conf_cnn=a.conf_cnn,conf_yolo=a.conf_yolo,imgsz=960,
        weights=str(a.weights),device=str(device),evaluacion='historica, exploratoria, etiquetas provisionales'),indent=2),encoding='utf-8')
    print('\n--- COMPARACION EXPLORATORIA ---')
    for r in totales:
        print(f"{r['modelo']}: aciertos {r['aciertos_cnn']} -> {r['aciertos_filtrados']} / {r['total']} | "
              f"errores emitidos {r['errores_filtrados']} | abstenciones {r['abstenciones']} | "
              f"falsas alertas en normal {r['falsas_alertas_antes']} -> {r['falsas_alertas_despues']} | "
              f"normales correctas {r['normales_correctas']}/{r['normales_total']} | "
              f"cobertura {r['cobertura']:.1%}")
    print('Resultados:',out.resolve())
    print('Una abstencion no cuenta como acierto. Ninguna infraccion ha sido confirmada.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('training/results/comparativa_v2'))
    p.add_argument('--externas',type=Path,default=Path('training/data/external_test'))
    p.add_argument('--weights',type=Path,default=Path.home()/'rf/yolo/yolo11n.pt')
    p.add_argument('--conf-cnn',type=float,default=0.5)
    p.add_argument('--conf-yolo',type=float,default=0.25)
    a=p.parse_args()
    if not (0 <= a.conf_cnn <= 1 and 0 < a.conf_yolo <= 1):
        p.error('Umbrales fuera de rango')
    main(a)
