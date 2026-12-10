"""Consolida inventario y detecta duplicados. No aprueba etiquetas ni crea train/val/test."""
import argparse, csv, hashlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from scipy.fftpack import dct

def phash64(im):
    x=np.asarray(im.convert("L").resize((32,32), Image.Resampling.LANCZOS), dtype=float)
    low=dct(dct(x,axis=0),axis=1)[:8,:8]
    return int("".join("1" if b else "0" for b in (low>np.median(low)).ravel()),2)

EXT = {'.jpg', '.jpeg', '.png'}
CLASSES = {'normal','crosswalk_violation','red_light_violation','stop_violation'}

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def write(p, rows, fields):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def latest(root, pattern, minimum=0):
    for p in sorted(root.glob(pattern), reverse=True):
        rows=read(p)
        if len(rows)>=minimum: return p,rows
    raise SystemExit('No se encontro un reporte completo: '+pattern)

def run(review, external):
    review=review.resolve(); external=external.resolve()
    out=review/('consolidado_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir(parents=True)
    rows=[]; issues=[]; seen=set()
    def add(p,source,cat,priority='',video='',frame='',detail='',partition='',group='',holdout=False,decision=''):
        p=p.resolve()
        if p in seen: return
        seen.add(p)
        try:
            if not p.is_relative_to(external if holdout else review): raise ValueError('Ruta fuera de carpeta permitida')
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB'); im.load()
                sha=hashlib.sha256(p.read_bytes()).hexdigest()
                pixels=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                ph=phash64(im); width,height=im.size
            rows.append(dict(ruta=str(p),fuente=source,categoria_provisional=cat,prioridad=priority,video=video,frame=frame,detalle=detail,particion_anterior=partition,grupo_origen=group,decision_previa=decision,externa=int(holdout),sha256=sha,sha_pixeles=pixels,phash=f'{ph:016x}',ancho=width,alto=height))
        except Exception as exc: issues.append(dict(ruta=str(p),error=str(exc)))
    decisions={}
    d=review/'revision_eventos_jaad.csv'
    if d.is_file(): decisions={(r['video'],r['categoria_provisional']):r['decision'] for r in read(d)}
    for pattern,n in [('yolo_*/reporte_yolo.csv',1502),('auditoria_anterior_*/reporte_yolo.csv',1359)]:
        p,report=latest(review,pattern,n); print('Reporte:',p.parent.name,len(report))
        for r in report:
            s,c,v=r['fuente'],r['categoria'],r.get('video','')
            # Unknown camera provenance stays explicitly unknown; no split is generated.
            g=('JAAD/'+v) if s=='JAAD' else ('RunningRedlight/'+('hanam' if 'hanam' in v.lower() else 'vungtau' if 'vungtau' in v.lower() else 'camara_no_identificada')) if s=='RunningRedlight' else ''
            add(review/r['ruta_relativa'],s,c,r['prioridad'],v,r.get('fotograma',''),r.get('detalle','')+' | '+r.get('motivo',''),r.get('particion_anterior',''),g,decision=decisions.get((v,c),'') if s=='JAAD' else '')
    p,report=latest(review,'nuevas_fuentes_*/crosswalk_manifest.csv',347)
    for r in report:
        if r.get('copia'): add(p.parent/r['copia'],'CrosswalkV2','crosswalk_violation',r['prioridad'],detail='Solapamiento geometrico: '+r['solapamiento'],partition=r['split_original'],group='CrosswalkV2/camara_01')
    for r in read(p.parent/'zenodo_manifest.csv'):
        add(p.parent/r['copia'],'Zenodo','sin_etiqueta',video=Path(r['video']).name,frame=r['frame'],group='Zenodo/fuente_completa')
    d=review/'jaad_seleccion/manifest.csv'
    if d.is_file():
        for r in read(d): add(d.parent/r['categoria']/r['imagen'],'JAAD',r['categoria'],'alta',r['video'],r['frame'],'Fotograma seleccionado; pendiente confirmacion',group='JAAD/'+r['video'],decision='infraccion_candidata')
    ds=sorted(review.glob('eventos_jaad_*/manifest_normal.csv'))
    if ds:
        d=ds[-1]
        for r in read(d): add(d.parent/'normal_candidata'/r['imagen'],'JAAD','normal','alta',r['video'],r['frame'],'Cumplimiento revisado; comprobar fotograma',group='JAAD/'+r['video'],decision='normal_candidata')
    d=review/'zenodo_candidatas_final/manifest.csv'
    if d.is_file():
        for r in read(d): add(d.parent/r['imagen'],'Zenodo','red_light_violation','alta',r['video'],r['frame'],'Evento seleccionado; pendiente confirmacion',group='Zenodo/fuente_completa')
    for p in sorted(external.rglob('*')):
        if p.is_file() and p.suffix.lower() in EXT:
            add(p,'PruebaExterna',p.relative_to(external).parts[0],group='PruebaExterna',holdout=True)
    # Exact pixel or perceptual matches are grouped; pHash matches are only alerts.
    parent=list(range(len(rows)))
    def find(i):
        while i!=parent[i]: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b: parent[b]=a
    bypix={}; hashes=[int(r['phash'],16) for r in rows]; pairs=0
    for i,r in enumerate(rows):
        pix=r['sha_pixeles']
        if pix in bypix: union(i,bypix[pix])
        else: bypix[pix]=i
        for j in range(i):
            if (hashes[i]^hashes[j]).bit_count()<=4:
                union(i,j); pairs+=1
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[find(i)].append(r)
    for gid, group in enumerate(groups.values(),1):
        cats={r['categoria_provisional'] for r in group if r['categoria_provisional'] in CLASSES}
        overlap=any(r['externa'] for r in group)
        exact=Counter(r['sha_pixeles'] for r in group)
        for r in group:
            r['grupo_similitud']=f'G{gid:05}';r['tam_grupo']=len(group);r['copias_pixeles']=exact[r['sha_pixeles']];r['conflicto_categoria']=int(len(cats)>1);r['posible_solapamiento_externo']=int(overlap and not r['externa'])
            r['estado']='reservada_externa' if r['externa'] else 'excluir_de_entrenamiento_por_ahora' if overlap or len(cats)>1 or r['decision_previa'] in ('ambiguo','descartar','normal_candidata') and r['categoria_provisional']!='normal' else 'pendiente_validacion'
            r['etiqueta_final']=''
    fields=['ruta','fuente','categoria_provisional','prioridad','video','frame','detalle','particion_anterior','grupo_origen','decision_previa','externa','sha256','sha_pixeles','phash','ancho','alto','grupo_similitud','tam_grupo','copias_pixeles','conflicto_categoria','posible_solapamiento_externo','estado','etiqueta_final']
    write(out/'inventario.csv',rows,fields)
    write(out/'incidencias.csv',issues,['ruta','error'])
    counts=Counter((r['fuente'],r['categoria_provisional'],r['prioridad'],r['estado']) for r in rows)
    summary=[dict(fuente=s,categoria=c,prioridad=p,estado=e,cantidad=n) for (s,c,p,e),n in sorted(counts.items())]
    write(out/'resumen.csv',summary,['fuente','categoria','prioridad','estado','cantidad'])
    print('\n--- CONSOLIDACION ---')
    for c,n in sorted(Counter(r['categoria_provisional'] for r in rows if not r['externa']).items()):print(c,n)
    print('Candidatas:',sum(not r['externa'] for r in rows),'| Externas:',sum(r['externa'] for r in rows))
    print('Copias exactas de pixeles adicionales:',len(rows)-len(bypix),'| Pares perceptualmente similares:',pairs)
    print('Grupos de similitud con varias imagenes:',sum(len(g)>1 for g in groups.values()))
    print('Grupos con categorias en conflicto:',sum(len({r['categoria_provisional'] for r in g if r['categoria_provisional'] in CLASSES})>1 for g in groups.values()))
    print('Candidatas con posible solapamiento externo:',sum(r['posible_solapamiento_externo'] for r in rows))
    print('Incidencias:',len(issues)); print('Resultados:',out)
    print('No se borraron imagenes, no se aprobaron etiquetas ni se generaron particiones.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--review',type=Path,default=Path(__file__).resolve().parents[1]/'data/review'); ap.add_argument('--external',type=Path,default=Path(__file__).resolve().parents[1]/'data/external_test'); a=ap.parse_args();run(a.review,a.external)
