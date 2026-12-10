"""Genera un ZIP experimental de 4 clases a partir del inventario consolidado.
No confirma infracciones. No modifica los originales. Requiere --aceptar-provisionales.
"""
import argparse,csv,json,random,zipfile,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
CLASSES=['crosswalk_violation','normal','red_light_violation','stop_violation']
SPLITS=['train','val','test']

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run(inventory,out,allow):
    rows=read(inventory); print('Inventario:',inventory,len(rows))
    selected=[]; rejected=Counter()
    for r in rows:
        c=r['categoria_provisional']; final=r.get('etiqueta_final','').strip(); s=r['fuente']
        if r['externa']=='1' or r['posible_solapamiento_externo']=='1' or r['conflicto_categoria']=='1' or r['estado'].startswith('excluir'):
            rejected['reserva/conflicto/solapamiento/decision previa']+=1;continue
        if c not in CLASSES:rejected['sin etiqueta']+=1;continue
        verified=final in CLASSES
        # Conservador: no usar fotogramas RR con recuadros o etiquetas de video,
        # ni solapamiento geometrico V2, ni eventos JAAD/Zenodo sin confirmar.
        weak=(r['prioridad']=='alta' and (s in {'DatasetAnterior','Roboflow'} or (s=='JAAD' and c=='normal')))
        if not verified and not (allow and weak):rejected['sin validacion o contexto insuficiente']+=1;continue
        r=dict(r);r['clase']=final if verified else c;r['tipo_etiqueta']='validada_en_inventario' if verified else 'provisional';selected.append(r)
    # Una imagen por grupo perceptual, preferir etiqueta validada y mayor resolucion.
    groups=defaultdict(list)
    for r in selected:groups[r['grupo_similitud']].append(r)
    unique=[]
    for g,rs in groups.items():
        if len({r['clase'] for r in rs})>1:rejected['conflicto final']+=len(rs);continue
        rs.sort(key=lambda r:(r['tipo_etiqueta']!='provisional',r['fuente']=='Roboflow',int(r['ancho'])*int(r['alto']),r['ruta']),reverse=True)
        unique.append(rs[0]);rejected['similares adicionales']+=len(rs)-1
    # Unir grupos de origen incluso si su representante procede de otra fuente.
    # Usar todos los registros del inventario para enlazar similitud y origen conocido.
    parent={}
    def find(k):
        parent.setdefault(k,k)
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    for r in rows:
        g='sim:'+r['grupo_similitud'];find(g)
        if r['grupo_origen']:union(g,'origen:'+r['grupo_origen'])
        # Sin identificador de escena para dataset anterior/Roboflow: no fingir independencia.
    blocks=defaultdict(list)
    for r in unique:blocks[find('sim:'+r['grupo_similitud'])].append(r)
    counts=Counter(r['clase'] for r in unique); print('Candidatas elegibles unicas:',dict(counts)); print('Exclusiones:',dict(rejected))
    if any(counts[c]<15 for c in CLASSES):raise SystemExit('Una clase tiene menos de 15 candidatas. No se creara un dataset de 4 clases insuficiente; revisar inventario.')
    keys=sorted(blocks); vec=np.array([[sum(r['clase']==c for r in blocks[k]) for c in CLASSES] for k in keys]); total=vec.sum(axis=0); targets=np.array([.70,.15,.15])[:,None]*total
    # Busqueda reproducible de asignacion de grupos, sin partir un grupo.
    rng=np.random.default_rng(42);best=None;bestscore=float('inf')
    for _ in range(500):
        assignment=rng.choice(3,size=len(keys),p=[.70,.15,.15]); actual=np.stack([vec[assignment==i].sum(axis=0) for i in range(3)])
        if (actual<np.array([5,3,3])[:,None]).any():continue
        score=float(np.sum(((actual-targets)/np.maximum(targets,1))**2))
        if score<bestscore:bestscore=score;best=assignment.copy()
    if best is None:raise SystemExit('No se pudo repartir por grupos con las cuatro clases presentes. Revisar grupos y etiquetas; no se relajara la separacion.')
    out=out.resolve();out.mkdir(parents=True,exist_ok=True); stamp=datetime.now().strftime('%Y%m%d_%H%M%S'); dest=out/f'dataset_experimental_{stamp}.zip'
    manifest=[]; distribution=Counter();root=inventory.resolve().parents[1]
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for k,i in zip(keys,best):
            for r in blocks[k]:
                p=Path(r['ruta']).resolve()
                if not p.is_relative_to(root) or not p.is_file():raise ValueError('Ruta invalida: '+str(p))
                name=f'{SPLITS[i]}/{r["clase"]}/{r["sha256"][:24]}{p.suffix.lower()}'
                z.write(p,name);distribution[SPLITS[i],r['clase']]+=1
                manifest.append(dict(archivo=name,fuente=r['fuente'],ruta_original=r['ruta'],clase=r['clase'],tipo_etiqueta=r['tipo_etiqueta'],grupo=k,grupo_similitud=r['grupo_similitud'],grupo_origen=r['grupo_origen'],sha256=r['sha256']))
        import io
        buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest);z.writestr('manifest.csv',buf.getvalue())
        z.writestr('metadata.json',json.dumps({'experimental':True,'labels_provisional':sum(r['tipo_etiqueta']=='provisional' for r in manifest),'counts':{s:{c:distribution[s,c] for c in CLASSES} for s in SPLITS},'limitations':'No independencia de camaras garantizada para fuentes sin ID de escena; pHash no detecta todos los duplicados; etiquetas provisionales no verifican infracciones.'},indent=2))
    print('\n--- DATASET EXPERIMENTAL ---')
    for s in SPLITS:print(s,dict((c,distribution[s,c]) for c in CLASSES),'total',sum(distribution[s,c] for c in CLASSES))
    print('Total:',len(manifest),'| Etiquetas provisionales:',sum(r['tipo_etiqueta']=='provisional' for r in manifest));print('ZIP:',dest)
    print('No se garantiza independencia de escenas sin procedencia. No usar para sanciones ni como validacion real de infracciones.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventario',type=Path);p.add_argument('--aceptar-provisionales',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[1]; files=sorted((root/'data/review').glob('consolidado_*/inventario.csv'))
    if not a.inventario and not files:raise SystemExit('Primero ejecutar consolidar_candidatas.py')
    run(a.inventario or files[-1],root/'data/processed',a.aceptar_provisionales)
