"""Filtro de candidatos por objetos COCO. No etiqueta infracciones ni modifica originales."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import quote
import os

REVIEW = Path(__file__).resolve().parents[1] / 'data' / 'review'
EXT = {'.jpg','.jpeg','.png'}
VEHICLES = {'car','motorcycle','bus','truck','bicycle'}
TARGET = VEHICLES | {'person','traffic light','stop sign'}


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def collect(root):
    items = []
    jaad = sorted(root.glob('extraccion_v1_*/jaad_manifest.csv'))
    rr = root/'running_redlight/manifest.csv'
    if not jaad or not rr.is_file():
        raise SystemExit('Faltan manifiestos JAAD o RunningRedlight en '+str(root))
    def add(path, source, category, video='', frame='', detail=''):
        path = path.resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Ruta fuera de review: '+str(path))
        items.append(dict(path=path, fuente=source, categoria=category, video=video, fotograma=frame, detalle=detail))
    for r in read_csv(jaad[-1]):
        s = r['situacion']
        cat = 'stop_violation' if s.startswith('revisar_stop') else 'red_light_violation' if s.startswith('revisar_rojo') else 'normal'
        add(jaad[-1].parent/r['imagen'], 'JAAD',cat,r['video'],r['frame'],s+' | '+r['accion']+' | '+r['semaforo'])
    for r in read_csv(rr):
        s = r['categoria_provisional']
        add(rr.parent/s/r['imagen'],'RunningRedlight','red_light_violation' if s=='revisar_red_light' else 'normal',r['video'],r['fotograma'],s+' | cross true='+r['cross_true']+' / false='+r['cross_false'])
    for cat in ['crosswalk_violation','red_light_violation']:
        folder=root/cat
        if not folder.is_dir():
            raise SystemExit('Falta carpeta: '+str(folder))
        for p in sorted(folder.rglob('*')):
            if p.is_file() and p.suffix.lower() in EXT:
                add(p,'Roboflow',cat,detail='Etiqueta original candidata; verificar contexto')
    return items


def priority(item, detections):
    # Confidence and relative area are heuristics, not evidence of violations.
    v = [d for d in detections if d['clase'] in VEHICLES and d['confianza'] >= .35 and d['area_relativa'] >= .003]
    signals = {d['clase'] for d in detections if d['confianza'] >= .25}
    cat = item['categoria']
    if cat in ('stop_violation','red_light_violation'):
        signal = 'stop sign' if cat=='stop_violation' else 'traffic light'
        if signal in signals and v:
            return 'alta','Senal y vehiculo detectados; verificar evento temporal'
        if signal in signals:
            return 'alta' if item['fuente']=='JAAD' else 'media','Senal detectada; posible vehiculo de la camara'
        if v or detections or item['fuente']=='JAAD':
            return 'media','Senal no confirmada por YOLO; conservar para revision'
        return 'baja','Sin objetos relevantes detectados; no descartar automaticamente'
    if v:
        return 'alta','Vehiculo visible; verificar contexto y etiqueta'
    if detections or item['fuente']=='JAAD':
        return 'media','Vehiculo no confirmado o pequeno; revisar contexto/camara'
    return 'baja','Sin objetos relevantes detectados; no descartar automaticamente'


def csv_write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)


def html_report(out, rows):
    data = []
    for r in rows:
        t=dict(r)
        t['url']=quote(Path(os.path.relpath(REVIEW/r['ruta_relativa'],out)).as_posix(),safe='/')
        t['detecciones']=json.loads(t.pop('detecciones_json'))
        data.append(t)
    encoded=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Filtro YOLO - CNN</title><style>
    *{box-sizing:border-box}body{background:#111823;color:#e7edf5;font:15px system-ui;margin:0}main{max-width:1300px;margin:auto;padding:24px}p,small{color:#b9c7d9}select,button{background:#24354b;color:white;padding:10px;border:1px solid #526580;border-radius:7px;font:inherit}button{cursor:pointer}a{color:#8dcaff}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:14px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}.card{border:1px solid #34455c;background:#1b2737;padding:12px;border-radius:10px;overflow-wrap:anywhere}.card img{width:100%;height:180px;object-fit:contain;background:#0a0e14}.alta{color:#8ae0b2}.media{color:#f5d28a}.baja,.error{color:#f2a4a4}.card p{margin:7px 0}.card strong{display:block;margin:5px 0}h1{margin-bottom:8px}</style><main><h1>Filtro de candidatas YOLO</h1><p>Prioridades automaticas, no etiquetas finales. No se han borrado ni movido originales. La ausencia de deteccion no demuestra la ausencia de objetos. Abre las imagenes para revisar el contexto. Las cifras son detecciones de YOLO, no probabilidades de infraccion.</p><div class="bar"><select id="cat"></select><select id="src"></select><select id="pri"></select><button id="prev">Anterior</button><span id="count"></span><button id="next">Siguiente</button></div><div id="grid" class="grid"></div></main><script>
    const data=__DATA__, $=id=>document.getElementById(id), pageSize=24;let page=0;
    const add=(el,tag,txt,cls)=>{let e=document.createElement(tag);e.textContent=txt;if(cls)e.className=cls;el.append(e);return e};
    for(const [id,key] of [['cat','categoria'],['src','fuente'],['pri','prioridad']]){const s=$(id);let op=add(s,'option','Todas');op.value='';for(const v of [...new Set(data.map(r=>r[key]))].sort()){op=add(s,'option',v);op.value=v;}s.onchange=()=>{page=0;render()};}
    function render(){const order={alta:0,media:1,baja:2,error:3};const rows=data.filter(r=>(!$('cat').value||r.categoria===$('cat').value)&&(!$('src').value||r.fuente===$('src').value)&&(!$('pri').value||r.prioridad===$('pri').value)).sort((a,b)=>order[a.prioridad]-order[b.prioridad]);const pages=Math.max(1,Math.ceil(rows.length/pageSize));page=Math.max(0,Math.min(page,pages-1));$('count').textContent=`${rows.length} candidatas | ${page+1}/${pages}`;$('prev').disabled=page===0;$('next').disabled=page+1>=pages;const grid=$('grid');grid.replaceChildren();for(const r of rows.slice(page*pageSize,(page+1)*pageSize)){const card=add(grid,'div','','card');const a=add(card,'a','');a.href=r.url;a.target='_blank';const im=add(a,'img','');im.src=r.url;im.loading='lazy';add(card,'strong',r.prioridad.toUpperCase()+' | '+r.categoria,r.prioridad);add(card,'small',r.fuente+' | '+r.video+' '+r.fotograma);add(card,'p',r.motivo);add(card,'p',`Vehiculos: ${r.vehiculos} | Peatones: ${r.peatones} | Semaforos: ${r.semaforos} | STOP: ${r.stop}`);add(card,'small',r.detalle);if(r.error)add(card,'p',r.error,'error');}}
    $('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};render();</script></html>'''
    (out/'revision_yolo.html').write_text(page.replace('__DATA__',encoded),encoding='utf-8')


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
    out=REVIEW/('yolo_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    print('GPU:',torch.cuda.get_device_name(0),'| Imagenes:',len(items),'| imgsz:',args.imgsz,'| batch:',args.batch)
    rows=[]
    def record(i,dets,error=''):
        counts=Counter(d['clase'] for d in dets)
        pri,reason=('error','No se pudo procesar') if error else priority(i,dets)
        rows.append(dict(fuente=i['fuente'],categoria=i['categoria'],video=i['video'],fotograma=i['fotograma'],detalle=i['detalle'],ruta_relativa=i['path'].relative_to(REVIEW.resolve()).as_posix(),prioridad=pri,motivo=reason,vehiculos=sum(counts[v] for v in VEHICLES),peatones=counts['person'],semaforos=counts['traffic light'],stop=counts['stop sign'],detecciones_json=json.dumps(dets,ensure_ascii=False),error=error))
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
    fields=['fuente','categoria','video','fotograma','detalle','ruta_relativa','prioridad','motivo','vehiculos','peatones','semaforos','stop','detecciones_json','error']
    csv_write(out/'reporte_yolo.csv',rows,fields)
    stats=defaultdict(Counter)
    for r in rows: stats[(r['fuente'],r['categoria'])][r['prioridad']]+=1
    summary=[dict(fuente=f,categoria=c,alta=n['alta'],media=n['media'],baja=n['baja'],error=n['error'],total=sum(n.values())) for (f,c),n in sorted(stats.items())]
    csv_write(out/'resumen_yolo.csv',summary,['fuente','categoria','alta','media','baja','error','total'])
    html_report(out,rows)
    print('\n--- RESULTADOS YOLO ---')
    for r in summary: print(f"{r['fuente']} | {r['categoria']}: alta {r['alta']} | media {r['media']} | baja {r['baja']} | errores {r['error']}")
    print('Total:',len(rows),'| Prioridades:',dict(Counter(r['prioridad'] for r in rows)))
    print('Resultados:',out)
    print('No se modificaron imagenes ni se asignaron etiquetas finales.')
    if any(r['error'] for r in rows): print('ATENCION: revisar columna error antes de continuar.')

if __name__=='__main__': main()
