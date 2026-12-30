#!/usr/bin/env python3
"""Incertidumbre geográfica mediante bootstrap externo de Random Forest."""
import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

BASE = Path(__file__).resolve().parent
OUTPUT = BASE.parent / 'Resultados' / 'incertidumbre'


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def vote(values):
    counts = Counter(values)
    winner, count = sorted(counts.items(), key=lambda p: (-p[1], p[0]))[0]
    p = np.array(list(counts.values())) / len(values)
    return winner, count / len(values), float(-np.sum(p * np.log2(p)))


def fit_predict(flat, hier, data, labels, indices, seed, args, architecture):
    x = data['X_train'][indices]
    y = data['y_train'][indices]
    test = data['X_test']
    params = dict(n_estimators=args.arboles, random_state=seed)
    if architecture == 'plano':
        model = RandomForestRegressor(**(flat.MODEL_PARAMETERS | params))
        xyz = flat.latlon_to_xyz(y)
        model.fit(x, xyz)
        coords, _ = flat.xyz_to_latlon(model.predict(test), xyz.mean(axis=0))
        return coords, None
    # Cambios locales al módulo importado; no se modifican los archivos 05/06.
    old_c, old_r = hier.CLASSIFIER_PARAMETERS, hier.REGRESSOR_PARAMETERS
    try:
        hier.CLASSIFIER_PARAMETERS = old_c | params
        hier.REGRESSOR_PARAMETERS = old_r | params
        r, c, t = (a[indices] for a in labels)
        classifiers = hier.train_hierarchical_classifiers(x, r, c, t, 2)
        predicted = hier.predict_hierarchy(test, 2, *classifiers)
        regressors = hier.train_regional_regressors(x, y, r)
        coords, _ = hier.predict_regional_coordinates(test, predicted[0], regressors)
        return coords, predicted
    finally:
        hier.CLASSIFIER_PARAMETERS, hier.REGRESSOR_PARAMETERS = old_c, old_r


def error_metrics(e):
    return dict(error_medio_km=float(np.mean(e)), error_mediano_km=float(np.median(e)),
                error_rmse_km=float(np.sqrt(np.mean(e**2))), error_p90_km=float(np.percentile(e,90)),
                error_maximo_km=float(np.max(e)))


def run(flat, hier, data, labels, truth, samples, seeds, args, architecture, out):
    tag = dict(familia=data['familia'], modelo=architecture, variante='con_aws' if data['include_aws'] else 'sin_aws', semilla=args.semilla, n_modelos=args.modelos, n_arboles=args.arboles)
    y = data['y_test']; meta = data['targets_test']; n = len(y)
    predictions, classes = [], []
    baseline, base_labels = fit_predict(flat, hier, data, labels, np.arange(len(data['X_train'])), args.semilla, args, architecture)
    for m, (idx, seed) in enumerate(zip(samples, seeds), 1):
        print(f'{tag["familia"]} {tag["variante"]} {architecture}: {m}/{args.modelos}', flush=True)
        pred, cls = fit_predict(flat, hier, data, labels, idx, seed, args, architecture)
        predictions.append(pred); classes.append(cls)
        errors = flat.haversine_km(y, pred)
        for i, item in enumerate(meta):
            row = dict(tag, miembro=m, semilla_modelo=seed, nodo_id=item['nodo_id'], ip=item['ip'], latitude_predicha=pred[i,0], longitude_predicha=pred[i,1], error_km=errors[i])
            if cls is not None:
                row.update(region_predicha=cls[0][i], pais_predicho=cls[1][i], ciudad_predicha=cls[2][i])
            out['predicciones_individuales'].append(row)
    p = np.array(predictions)
    xyz = flat.latlon_to_xyz(p.reshape(-1,2)).reshape(args.modelos,n,3).mean(axis=0)
    # En caso de cancelación de vectores, usar la primera predicción individual.
    invalid = np.linalg.norm(xyz,axis=1) < 1e-12
    xyz[invalid] = flat.latlon_to_xyz(p[0])[invalid]
    center, _ = flat.xyz_to_latlon(xyz, np.array([1.,0.,0.]))
    distances = np.array([flat.haversine_km(center, member) for member in p])
    indicators = dict(dispersion_media_km=distances.mean(axis=0), dispersion_mediana_km=np.median(distances,axis=0), dispersion_p90_km=np.percentile(distances,90,axis=0), dispersion_maxima_km=distances.max(axis=0))
    error = flat.haversine_km(y, center); base_error = flat.haversine_km(y, baseline)
    extra = [{} for _ in meta]; classification = {}; baseline_classification = {}
    if architecture == 'jerarquico':
        # Votos condicionados para mantener una ruta geográfica coherente.
        for i in range(n):
            paths = [tuple(str(c[j][i]) for j in range(3)) for c in classes]
            chosen = []; subset = paths
            for j, name in enumerate(('region','pais','ciudad')):
                # Entropía marginal de rutas completas hasta este nivel.
                _, consensus, entropy = vote([path[:j+1] for path in paths])
                winner, _, _ = vote([path[j] for path in subset]); chosen.append(winner)
                subset = [path for path in subset if path[j] == winner]
                extra[i].update({name+'_real':truth[j][i], name+'_predicha':winner, 'entropia_'+name:entropy, 'consenso_'+name:consensus})
        for j,name in enumerate(('region','pais','ciudad')):
            indicators['entropia_'+name] = np.array([r['entropia_'+name] for r in extra])
            indicators['desacuerdo_'+name] = 1-np.array([r['consenso_'+name] for r in extra])
            js = (1,2) if j==2 else (j,)
            names = ('region','pais','ciudad')
            classification['accuracy_'+name] = np.mean([all(extra[i][names[k]+'_predicha']==truth[k][i] for k in js) for i in range(n)])
            baseline_classification['accuracy_'+name] = np.mean(np.logical_and.reduce([base_labels[k]==truth[k] for k in js]))
    for i,item in enumerate(meta):
        out['predicciones'].append(dict(tag, nodo_id=item['nodo_id'], ip=item['ip'], latitude_real=y[i,0], longitude_real=y[i,1], latitude_predicha=center[i,0], longitude_predicha=center[i,1], error_km=error[i], error_referencia_km=base_error[i], latitude_referencia=baseline[i,0], longitude_referencia=baseline[i,1], respaldo_centro=bool(invalid[i]), **({k:v[i] for k,v in indicators.items()} | extra[i])))
    for method,e,cl in [('ensemble',error,classification),('referencia',base_error,baseline_classification)]:
        out['metricas'].append(dict(tag, metodo=method, n_targets=n, n_train=len(data['X_train']), n_landmarks=len(data['landmark_ids']), landmarks_aws=data['landmarks_aws'], **error_metrics(e), **cl))
    rng = np.random.default_rng(args.semilla)
    random_orders = np.array([rng.permutation(n) for _ in range(args.rechazos_aleatorios)])
    for name, u in indicators.items():
        rho,pval = (spearmanr(u,error) if n>=3 and np.ptp(u)>0 and np.ptp(error)>0 else (np.nan,np.nan))
        out['correlaciones'].append(dict(tag, indicador=name, n_targets=n, spearman_rho=rho, p_valor_exploratorio=pval))
        # Desempate aleatorio reproducible, independiente del error real.
        order = np.lexsort((np.random.default_rng(args.semilla).random(n),u))
        oracle = np.argsort(error)
        for pct in range(0,81,10):
            keep = max(1,n-int(n*pct/100))
            random_errors = error[random_orders[:,:keep]]
            out['curvas_rechazo'].append(dict(tag, indicador=name, rechazo_objetivo_pct=pct, rechazo_real_pct=100*(n-keep)/n, n_conservados=keep, **error_metrics(error[order[:keep]]), error_medio_aleatorio_km=random_errors.mean(), error_mediano_aleatorio_km=np.median(random_errors,axis=1).mean(), error_medio_oraculo_km=error[oracle[:keep]].mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelos',type=int,default=20)
    parser.add_argument('--arboles',type=int,default=500)
    parser.add_argument('--semilla',type=int,default=42)
    parser.add_argument('--rechazos-aleatorios',type=int,default=1000)
    args=parser.parse_args()
    if args.modelos<2 or args.arboles<1 or args.rechazos_aleatorios<1 or not 0<=args.semilla<2**32:
        parser.error('Se requieren al menos dos modelos, valores positivos y semilla uint32.')
    prep=load('04_preparar_experimentos'); flat=load('05_modelo_plano'); hier=load('06_modelo_jerarquico')
    mapping=(*hier.load_region_mapping(),hier.load_city_mapping())
    out={k:[] for k in ('metricas','predicciones','predicciones_individuales','correlaciones','curvas_rechazo','bootstrap','particiones')}
    config=dict(vars(args), train_ratio=.8, imputacion='medianas fijas del entrenamiento completo', nivel_jerarquico=2, parametros_plano=flat.MODEL_PARAMETERS | dict(n_estimators=args.arboles), parametros_clasificador=hier.CLASSIFIER_PARAMETERS | dict(n_estimators=args.arboles), parametros_regresor=hier.REGRESSOR_PARAMETERS | dict(n_estimators=args.arboles))
    for family in ('IPv4','IPv6'):
        variants=[prep.preparar_experimento(family,seed=args.semilla,include_aws=a) for a in (False,True)]
        first=variants[0]
        for part in ('train','test'):
            keys=lambda d:[(m['nodo_id'],m['ip']) for m in d['targets_'+part]]
            if keys(first)!=keys(variants[1]): raise ValueError('Particiones AWS no coincidentes')
        ids=np.array(first['target_ids_train']); test_ids=first['target_ids_test']
        if set(ids)&set(test_ids): raise ValueError('Fuga de nodos entre entrenamiento y evaluación')
        if len(set(ids))!=len(ids) or len(set(test_ids))!=len(test_ids): raise ValueError('IDs repetidos: revisar partición del módulo 04')
        rng=np.random.default_rng(args.semilla)
        samples=[rng.integers(0,len(ids),size=len(ids)) for _ in range(args.modelos)]
        seeds=[int(s) for s in rng.choice(2**32,size=args.modelos,replace=False)]
        for m,(idx,seed) in enumerate(zip(samples,seeds),1):
            for i,count in enumerate(np.bincount(idx,minlength=len(ids))):
                out['bootstrap'].append(dict(familia=family, miembro=m, semilla_modelo=seed,nodo_id=ids[i], multiplicidad=int(count)))
        for data in variants:
            if data['include_aws'] and not data['landmarks_aws']: raise ValueError(f'{family}: no hay landmarks AWS utilizables')
            labels=hier.build_labels(data['targets_train'],*mapping); truth=hier.build_labels(data['targets_test'],*mapping)
            for part in ('train','test'):
                for item in data['targets_'+part]:
                    out['particiones'].append(dict(familia=family,variante='con_aws' if data['include_aws'] else 'sin_aws',particion=part,nodo_id=item['nodo_id'],ip=item['ip']))
            for architecture in ('plano','jerarquico'):
                run(flat,hier,data,labels,truth,samples,seeds,args,architecture,out)
    dest=OUTPUT/f'm_{args.modelos}_a_{args.arboles}_{args.semilla}'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in out.items():
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    (dest/'configuracion.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Resultados: {dest}')


if __name__=='__main__':
    main()
