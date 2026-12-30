#!/usr/bin/env python3
"""Generalización a ASN y regiones no observados. Sin modificar módulos 04–06."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor

BASE = Path(__file__).resolve().parent
OUTPUT = BASE.parent / 'Resultados' / 'experimentos_ood'


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_data(prep, hier, family):
    ripe, targets = prep.load_nodes(family)
    matrix, ips = prep.load_matrix(family)
    r = [k for k in ripe if k in matrix]
    a = [k for k in prep.load_aws_landmarks(family) if k in matrix]
    if not r or not a or set(r) & set(a):
        raise ValueError('Landmarks RIPE/AWS ausentes o ambiguos')
    mapping, aliases, regions = hier.load_region_mapping()
    asns = {}
    with prep.NODES_FILE.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if 'asn' not in (reader.fieldnames or []):
            raise ValueError('Falta columna asn')
        for row in reader:
            if prep.normalize_family(row['familia']) == family and prep.parse_bool(row['target']) and not prep.is_aws(row['origen']):
                ip = prep.normalize_ip(row['ip'])
                value = (row['asn'] or '').strip().upper().removeprefix('AS')
                asns[ip] = str(int(value)) if value.isdecimal() and 0 < int(value) <= 4294967295 else ''
    meta = sorted((targets[ip] for ip in ips if ip in targets), key=lambda x:x['ip'])
    X, y, meta = prep.build_samples(meta, matrix, r+a)
    eligible = np.any(np.isfinite(X[:, :len(r)]), axis=1)
    excluded = []
    for i, m in enumerate(meta):
        m['asn'] = asns.get(m['ip'], '')
        m['region'] = mapping.get(hier.normalize_country(m['country'], aliases), '')
        reason = ';'.join(s for condition,s in [(not eligible[i],'sin_rtt_ripe'),(not m['asn'],'sin_asn_valido'),(not m['region'],'sin_region_valida')] if condition)
        if reason:
            eligible[i] = False
            excluded.append(dict(familia=family, **m, motivo=reason))
    meta = [m for m,k in zip(meta,eligible) if k]
    if len(meta)<2 or len({m['nodo_id'] for m in meta}) != len(meta):
        raise ValueError('Muestras insuficientes o identificadores de nodo duplicados')
    return X[eligible], y[eligible], meta, r, a, regions, excluded


def prepare(X, train, test, nr):
    # Elegibilidad común basada exclusivamente en RIPE y entrenamiento.
    valid = np.any(np.isfinite(X[train,:nr]),axis=0)
    if not valid.any():
        raise ValueError('Sin landmarks RIPE en entrenamiento')
    cols = np.flatnonzero(valid)
    tr = train[np.any(np.isfinite(X[np.ix_(train,cols)]),axis=1)]
    te = test[np.any(np.isfinite(X[np.ix_(test,cols)]),axis=1)]
    if not len(tr) or not len(te):
        raise ValueError('Sin targets utilizables tras filtrar RTT')
    return tr,te


def features(X,tr,te,ncols):
    valid = np.any(np.isfinite(X[tr,:ncols]),axis=0)
    cols = np.flatnonzero(valid)
    train = X[np.ix_(tr,cols)].copy()
    test = X[np.ix_(te,cols)].copy()
    med = np.nanmedian(train,axis=0)
    for arr in (train,test):
        i,j = np.where(~np.isfinite(arr))
        arr[i,j] = med[j]
    return train,test,cols,med


def partitions(meta, seed, ratio):
    n = len(meta)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    size = max(1,min(n-1,int(n*ratio)))
    yield 'iid','general','referencia',order[:size],order[size:]
    asns = np.array([m['asn'] for m in meta])
    regs = np.array([m['region'] for m in meta])
    if len(set(asns))>=2:
        tr,te = next(GroupShuffleSplit(n_splits=1,test_size=1-ratio,random_state=seed).split(order,groups=asns))
        yield 'asn','grupos_asn','ood',tr,te
    if len(set(regs))>=2:
        for tr,te in LeaveOneGroupOut().split(order,groups=regs):
            yield 'region',str(regs[te[0]]),'ood',tr,te


def evaluate(flat,hier,X,y,meta,r,a,tr,te,tag,results):
    regs = np.array([m['region'] for m in meta],dtype=object)
    asns = np.array([m['asn'] for m in meta])
    for aws in (False,True):
        variant = 'con_aws' if aws else 'sin_aws'
        xt,xv,cols,med = features(X,tr,te,len(r)+len(a) if aws else len(r))
        base = dict(tag,variante=variant,n_train=len(tr),n_targets=len(te),n_landmarks=len(cols),landmarks_aws=int(sum(cols>=len(r))),asn_compartidos=len(set(asns[tr]) & set(asns[te])),regions_compartidas=len(set(regs[tr]) & set(regs[te])))
        for c,m in zip(cols,med):
            results['landmarks'].append(dict(tag,variante=variant,nodo_id=(r+a)[c],mediana_train=float(m)))
        xyz = flat.latlon_to_xyz(y[tr])
        model = RandomForestRegressor(**flat.MODEL_PARAMETERS).fit(xt,xyz)
        pred,fallback = flat.xyz_to_latlon(model.predict(xv),xyz.mean(axis=0))
        classifier = hier.fit_classifier_or_constant(xt,regs[tr])
        rp = hier.predict_classifier(classifier,xv)
        regressors = hier.train_regional_regressors(xt,y[tr],regs[tr])
        hp,hfallback = hier.predict_regional_coordinates(xv,rp,regressors)
        for arch,p,labels,fb in [('plano',pred,None,fallback),('jerarquico',hp,rp,hfallback)]:
            errors = flat.haversine_km(y[te],p)
            metrics = {k:v for k,v in flat.calculate_metrics(y[te],p).items() if k.startswith('error_')}
            results['metricas'].append(dict(base,modelo=arch,**metrics,accuracy_region=float(np.mean(labels==regs[te])) if labels is not None else '',predicciones_respaldo=fb))
            for j,i in enumerate(te):
                results['predicciones'].append(dict(tag,variante=variant,modelo=arch,nodo_id=meta[i]['nodo_id'],ip=meta[i]['ip'],asn=asns[i],region_real=regs[i],region_predicha=labels[j] if labels is not None else '',asn_visto=bool(asns[i] in asns[tr]),region_vista=bool(regs[i] in regs[tr]),latitude_real=y[i,0],longitude_real=y[i,1],latitude_predicha=p[j,0],longitude_predicha=p[j,1],error_km=errors[j],rtt_observados=int(np.isfinite(X[i,cols]).sum())))


def run_family(prep,flat,hier,family,args,results):
    X,y,meta,r,a,regions,excluded = load_data(prep,hier,family)
    results['exclusiones'].extend(excluded)
    for kind in ('asn','region'):
        values = [m[kind] for m in meta]
        for value in sorted(set(values) | (set(regions) if kind=='region' else set())):
            results['distribucion'].append(dict(familia=family,tipo=kind,grupo=value,n_targets=values.count(value)))
    rng = np.random.default_rng(args.semilla)
    for scenario,group,method,tr0,te0 in partitions(meta,args.semilla,args.proporcion_entrenamiento):
        tag = dict(familia=family,escenario=scenario,grupo=group,semilla=args.semilla)
        try:
            tr,te = prepare(X,tr0,te0,len(r))
        except ValueError as e:
            results['ejecuciones'].append(dict(tag,metodo=method,estado='no_evaluable',motivo=str(e)))
            continue
        plans = [(method,tr0,te0,tr,te)]
        if method=='ood':
            # Referencia aleatoria de igual tamaño efectivo, sin garantizar mismos targets.
            # No seleccionar la referencia por su error ni por sus etiquetas.
            order = rng.permutation(len(meta))
            rt,rv = order[:len(tr)],order[len(tr):len(tr)+len(te)]
            try:
                ct,cv = prepare(X,rt,rv,len(r))
                plans.append(('referencia_equivalente',rt,rv,ct,cv))
            except ValueError as e:
                results['ejecuciones'].append(dict(tag,metodo='referencia_equivalente',estado='no_evaluable',motivo=str(e)))
        for mode,initial_tr,initial_te,train,test in plans:
            t = dict(tag,metodo=mode)
            if mode=='ood':
                key = scenario
                if {meta[i][key] for i in train} & {meta[i][key] for i in test}:
                    raise RuntimeError('Fuga de grupos OOD')
            for partition,initial,final in [('train',initial_tr,train),('test',initial_te,test)]:
                kept = set(final)
                for i in initial:
                    results['particiones'].append(dict(t,particion=partition,nodo_id=meta[i]['nodo_id'],ip=meta[i]['ip'],asn=meta[i]['asn'],region=meta[i]['region'],utilizado=bool(i in kept)))
            print(f'{family} | {scenario} | {group} | {mode} | train={len(train)} test={len(test)}',flush=True)
            evaluate(flat,hier,X,y,meta,r,a,train,test,t,results)
            results['ejecuciones'].append(dict(t,estado='ok',motivo='',n_train_inicial=len(initial_tr),n_test_inicial=len(initial_te),n_train=len(train),n_test=len(test)))


def comparisons(rows):
    keys = ('familia','escenario','grupo','semilla','variante','modelo')
    refs = {tuple(r[k] for k in keys):r for r in rows if r['metodo']=='referencia_equivalente'}
    out=[]
    for row in rows:
        if row['metodo']!='ood': continue
        key=tuple(row[k] for k in keys)
        if key not in refs: continue
        ref=refs[key]
        result=dict(zip(keys,key),n_train_ood=row['n_train'],n_train_ref=ref['n_train'],n_test_ood=row['n_targets'],n_test_ref=ref['n_targets'],tamano_equivalente=row['n_train']==ref['n_train'] and row['n_targets']==ref['n_targets'])
        for metric in ('error_medio_km','error_mediano_km','error_rmse_km','error_p90_km','error_maximo_km','accuracy_region'):
            a,b=row[metric],ref[metric]
            if a=='' or b=='': continue
            result.update({metric+'_ood':a,metric+'_ref':b,metric+'_delta':a-b,metric+'_delta_pct':100*(a-b)/b if b else ''})
        out.append(result)
    return out


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or ['sin_registros'])
        writer.writeheader(); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semilla',type=int,default=42)
    parser.add_argument('--proporcion-entrenamiento',type=float,default=.8)
    args=parser.parse_args()
    if not 0<=args.semilla<2**32 or not 0<args.proporcion_entrenamiento<1:
        parser.error('Semilla o proporción inválida')
    prep,flat,hier=[load(n) for n in ('04_preparar_experimentos','05_modelo_plano','06_modelo_jerarquico')]
    results={k:[] for k in ('metricas','predicciones','particiones','landmarks','distribucion','exclusiones','ejecuciones')}
    for family in ('IPv4','IPv6'):
        run_family(prep,flat,hier,family,args,results)
    results['comparaciones']=comparisons(results['metricas'])
    out=OUTPUT / f'p_{args.proporcion_entrenamiento:g}_{args.semilla}'
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in results.items(): write_csv(out/(name+'.csv'),rows)
    config=dict(vars(args),modelo_plano=flat.MODEL_PARAMETERS,clasificador=hier.CLASSIFIER_PARAMETERS,regresor=hier.REGRESSOR_PARAMETERS,nivel_jerarquico=0,referencia='aleatoria de tamaño equivalente previsto; targets no necesariamente iguales',imputacion='medianas exclusivamente train',asn='GroupShuffleSplit sobre grupos, no sobre número exacto de targets')
    (out/'configuracion.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Resultados: {out}')


if __name__=='__main__':
    main()
