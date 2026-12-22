#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluación temporal emparejada de geolocalización IP (landmarks AWS)."""
import argparse
import csv
import importlib.util
import ipaddress
import json
import sys
import hashlib
from scipy.stats import wilcoxon
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / 'Datos' / 'procesados'
OUTPUT = BASE.parent / 'Resultados' / 'robustez_temporal_AWS'


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ip(value):
    return str(ipaddress.ip_address(value.strip()))


def truth(value):
    return str(value).strip().lower() in {'true', '1', 'yes', 'si', 'sí'}


def family_matches(value, version):
    return str(value).strip().lower() in {str(version), f'ipv{version}'}


def load_nodes(version):
    landmarks, targets = {'AWS_ES', 'AWS_DE', 'AWS_US', 'AWS_NZ'}, {}
    with (DATA / 'nodos.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if not family_matches(row['familia'], version):
                continue
            if 'aws' in row['origen'].lower() or row['nodo_id'].upper().startswith('AWS'):
                continue
            if not truth(row['target']):
                continue
            try:
                address = ip(row['ip'])
                lat, lon = float(row['latitude']), float(row['longitude'])
            except (ValueError, TypeError):
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            if address in targets:
                raise ValueError(f'Target IP duplicado en nodos.csv: {address}')
            targets[address] = dict(row, latitude=lat, longitude=lon, ip=address)
    return landmarks, targets


def load_matrix(version, year):
    path = DATA.parent / 'matrices' / f'matriz_rtt_ipv{version}_AWS_{year}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        # Primera columna: ID del landmark; restantes: IP de los targets.
        addresses = [ip(v) for v in header[1:]]
        if len(set(addresses)) != len(addresses):
            raise ValueError(f'IP duplicada en {path}')
        rows = {}
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f'Fila de longitud incorrecta en {path}: {row[0]}')
            key = row[0].strip()
            if key in rows:
                raise ValueError(f'Landmark duplicado: {key}')
            values = []
            for cell in row[1:]:
                try:
                    v = float(cell)
                except ValueError:
                    v = np.nan
                values.append(v if np.isfinite(v) and v >= 0 else np.nan)
            rows[key] = dict(zip(addresses, values))
    return rows, set(addresses)


def raw_matrix(rows, targets, landmarks):
    return np.array([[rows[l].get(t, np.nan) for l in landmarks] for t in targets], dtype=float)


class InsufficientData(ValueError):
    pass


def prepare(version, args):
    allowed, metadata = load_nodes(version)
    a, ta = load_matrix(version, '2026-12')
    b, tb = load_matrix(version, '2027-01')
    for period, rows in (('2026-12', a), ('2027-01', b)):
        unexpected = rows.keys() - allowed
        if unexpected:
            raise ValueError(f'Landmarks inesperados en {period}: {sorted(unexpected)}')
    landmarks = sorted(allowed & a.keys() & b.keys())
    targets = sorted(metadata.keys() & ta & tb)
    if not landmarks or not targets:
        raise ValueError('No hay landmarks o targets comunes. Comprueba los identificadores de las matrices.')
    x25, x26 = raw_matrix(a, targets, landmarks), raw_matrix(b, targets, landmarks)
    # Umbral referido a las cuatro instancias previstas, fijo por familia.
    initial_landmarks = len(allowed)
    minimum = max(args.min_rtt, int(np.ceil(initial_landmarks * args.min_cobertura / 100)))
    eligible = (np.isfinite(x25).sum(1) >= args.min_rtt) & (np.isfinite(x26).sum(1) >= args.min_rtt)
    # Agrupar por nodo, para que dos IP del mismo nodo no crucen la partición.
    groups = sorted({metadata[t]['nodo_id'] for t, ok in zip(targets, eligible) if ok})
    if len(groups) < 2:
        raise InsufficientData('No hay suficientes nodos comunes para dividir entrenamiento y evaluación.')
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(groups)
    n = max(1, min(len(groups)-1, int(len(groups)*args.train_ratio)))
    train_groups = set(order[:n])
    train = np.array([ok and metadata[t]['nodo_id'] in train_groups for t, ok in zip(targets, eligible)])
    test = eligible & ~train
    # Selección de columnas e imputación exclusivamente con RTT de entrenamiento de diciembre de 2026.
    keep = np.isfinite(x25[train]).any(0)
    x25, x26 = x25[:, keep], x26[:, keep]
    landmarks = [l for l, ok in zip(landmarks, keep) if ok]
    if not landmarks:
        raise InsufficientData('No hay columnas utilizables en entrenamiento.')
    c25, c26 = np.isfinite(x25).sum(1), np.isfinite(x26).sum(1)
    train &= c25 >= minimum
    test &= (c25 >= minimum) & (c26 >= minimum)
    if not train.any() or not test.any():
        raise InsufficientData('Partición vacía después de aplicar el mínimo de RTT.')
    # Una segunda selección evita columnas vacías tras excluir filas de entrenamiento.
    keep = np.isfinite(x25[train]).any(0)
    x25, x26 = x25[:, keep], x26[:, keep]
    landmarks = [l for l, ok in zip(landmarks, keep) if ok]
    c25, c26 = np.isfinite(x25).sum(1), np.isfinite(x26).sum(1)
    test &= (c25 >= minimum) & (c26 >= minimum)
    raw25, raw26 = c25.copy(), c26.copy()
    common = np.isfinite(x25) & np.isfinite(x26)
    shared = common.sum(1)
    if args.cobertura_emparejada:
        test &= shared >= minimum
        x25[test] = np.where(common[test], x25[test], np.nan)
        x26[test] = np.where(common[test], x26[test], np.nan)
    c25, c26 = np.isfinite(x25).sum(1), np.isfinite(x26).sum(1)
    if not test.any():
        raise InsufficientData('No quedan targets de evaluación con cobertura suficiente.')
    medians = np.nanmedian(x25[train], axis=0)
    def impute(x):
        return np.where(np.isfinite(x), x, medians)
    y = np.array([[metadata[t]['latitude'], metadata[t]['longitude']] for t in targets])
    return dict(X_train=impute(x25[train]), X_2026_12=impute(x25[test]), X_2027_01=impute(x26[test]),
                y_train=y[train], y_test=y[test], meta_train=[metadata[t] for t, ok in zip(targets, train) if ok],
                meta_test=[metadata[t] for t, ok in zip(targets, test) if ok], landmarks=landmarks,
                medians=medians, coverage_2026_12=c25[test], coverage_2027_01=c26[test],
                initial_landmarks=initial_landmarks, minimum=minimum,
                raw25=raw25[test], raw26=raw26[test], shared=shared[test],
                audit=[dict(ip=t, nodo_id=metadata[t]['nodo_id'], rtt_2026_12=int(c25[i]), rtt_2027_01=int(c26[i]),
                            raw_rtt_2026_12=int(raw25[i]), raw_rtt_2027_01=int(raw26[i]), shared_rtt=int(shared[i]),
                            initial_partition='train' if metadata[t]['nodo_id'] in train_groups else 'test',
                            partition='train' if train[i] else 'test' if test[i] else 'excluded') for i,t in enumerate(targets)])


def fit_classifier(X, y, params):
    classes = np.unique(y)
    return classes[0] if len(classes) == 1 else RandomForestClassifier(**params).fit(X, y)


def predict_classifier(model, X):
    return model.predict(X) if hasattr(model, 'predict') else np.repeat(model, len(X))


def fit_hierarchy(X, y, labels, flat, hier):
    regions, countries, cities = map(np.asarray, labels)
    p = hier.CLASSIFIER_PARAMETERS
    root = fit_classifier(X, regions, p)
    country_models, city_models, regressors = {}, {}, {}
    xyz = flat.latlon_to_xyz(y)
    for region in np.unique(regions):
        mask = regions == region
        country_models[region] = fit_classifier(X[mask], countries[mask], p)
        regressors[region] = (RandomForestRegressor(**hier.REGRESSOR_PARAMETERS).fit(X[mask], xyz[mask]), xyz[mask].mean(0))
    for country in np.unique(countries):
        mask = countries == country
        city_models[country] = fit_classifier(X[mask], cities[mask], p)
    return root, country_models, city_models, regressors


def predict_hierarchy(models, X, flat):
    root, country_models, city_models, regressors = models
    regions = predict_classifier(root, X)
    countries, cities = np.empty(len(X), dtype=object), np.empty(len(X), dtype=object)
    coordinates = np.empty((len(X), 2))
    for region in np.unique(regions):
        mask = regions == region
        countries[mask] = predict_classifier(country_models[region], X[mask])
        model, fallback = regressors[region]
        coordinates[mask], _ = flat.xyz_to_latlon(model.predict(X[mask]), fallback)
    for country in np.unique(countries):
        mask = countries == country
        cities[mask] = predict_classifier(city_models[country], X[mask])
    return coordinates, (regions, countries, cities)


def metrics(errors):
    return dict(n=len(errors), mean_km=float(np.mean(errors)), median_km=float(np.median(errors)),
                rmse_km=float(np.sqrt(np.mean(errors**2))), p90_km=float(np.percentile(errors, 90)), max_km=float(np.max(errors)))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(version, args, flat, hier):
    d = prepare(version, args)
    X, y = d['X_train'], d['y_train']
    mapping, aliases, regions = hier.load_region_mapping()
    cities = hier.load_city_mapping()
    train_labels = hier.build_labels(d['meta_train'], mapping, aliases, regions, cities)
    test_labels = tuple(map(np.asarray, hier.build_labels(d['meta_test'], mapping, aliases, regions, cities)))
    xyz = flat.latlon_to_xyz(y)
    reg = RandomForestRegressor(**flat.MODEL_PARAMETERS).fit(X, xyz)
    hierarchy = fit_hierarchy(X, y, train_labels, flat, hier)
    results, predictions, comparison = [], [], []
    for year in ('2026-12', '2027-01'):
        xt = d[f'X_{year.replace(chr(45), chr(95))}']
        planar, _ = flat.xyz_to_latlon(reg.predict(xt), xyz.mean(0))
        hierarchical, labels = predict_hierarchy(hierarchy, xt, flat)
        for name, level, coords in [('plano', -1, planar)] + [('jerarquico', i, hierarchical) for i in range(3)]:
            errors = np.asarray(flat.haversine_km(d['y_test'], coords), dtype=float)
            row = dict(family=f'IPv{version}', model=name, level=level, period=year, **metrics(errors))
            if level >= 0:
                row['accuracy_region'] = float(np.mean(labels[0] == test_labels[0]))
            if level >= 1:
                row['accuracy_country'] = float(np.mean(labels[1] == test_labels[1]))
            if level >= 2:
                row['accuracy_country_city'] = float(np.mean((labels[1] == test_labels[1]) & (labels[2] == test_labels[2])))
            results.append(row)
            for i, meta in enumerate(d['meta_test']):
                pred = dict(family=f'IPv{version}', model=name, level=level, period=year, ip=meta['ip'], nodo_id=meta['nodo_id'],
                            latitude_true=d['y_test'][i,0], longitude_true=d['y_test'][i,1], latitude_pred=coords[i,0], longitude_pred=coords[i,1],
                            error_km=errors[i], observed_rtt=int(d[f'coverage_{year.replace(chr(45), chr(95))}'][i]), total_landmarks=len(d['landmarks']), raw_observed_rtt=int(d['raw25' if year == '2026-12' else 'raw26'][i]), shared_rtt=int(d['shared'][i]))
                for j, field in enumerate(('region', 'country', 'city')):
                    if level >= j:
                        pred[field+'_true'] = test_labels[j][i]
                        pred[field+'_pred'] = labels[j][i]
                predictions.append(pred)
    for a in [r for r in results if r['period'] == '2026-12']:
        b = next(r for r in results if r['period'] == '2027-01' and r['model'] == a['model'] and r['level'] == a['level'])
        row = {k:a[k] for k in ('family','model','level','n')}
        for k in a:
            if k in {'family', 'model', 'level', 'n', 'period'}:
                continue
            row[k+'_2026_12'], row[k+'_2027_01'] = a[k], b[k]
            row[k+'_delta'] = b[k]-a[k]
            row[k+'_delta_pct'] = 100*(b[k]-a[k])/a[k] if a[k] else None
        e25 = np.array([p['error_km'] for p in predictions if p['period']=='2026-12' and p['model']==a['model'] and p['level']==a['level']])
        e26 = np.array([p['error_km'] for p in predictions if p['period']=='2027-01' and p['model']==a['model'] and p['level']==a['level']])
        delta = e26-e25
        # Remuestreo por nodo: conserva el emparejamiento y agrupa IP del mismo nodo.
        ids = np.array([m['nodo_id'] for m in d['meta_test']])
        groups = [delta[ids==g] for g in np.unique(ids)]
        node_delta = np.array([g.mean() for g in groups])
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, len(groups), size=(args.bootstrap, len(groups)))
        sums = np.array([g.sum() for g in groups]); counts = np.array([len(g) for g in groups])
        boot = sums[idx].sum(1)/counts[idx].sum(1)
        row.update(n_nodes=len(groups), n_worse=int((delta>0).sum()), n_better=int((delta<0).sum()),
                   n_equal=int((delta==0).sum()), wilcoxon_p=float(wilcoxon(node_delta).pvalue) if len(groups)>=2 and np.any(node_delta!=0) else (1.0 if len(groups)>=2 else None),
                   mean_delta_ci95_low=float(np.percentile(boot,2.5)) if len(groups)>=2 else None,
                   mean_delta_ci95_high=float(np.percentile(boot,97.5)) if len(groups)>=2 else None)
        comparison.append(row)
    config = dict(seed=args.seed, train_ratio=args.train_ratio, min_rtt=args.min_rtt, train_period='2026-12', future_period='2027-01',
                  initial_landmarks=d['initial_landmarks'], effective_min_rtt=d['minimum'], n_train=len(X), n_test=len(d['y_test']), n_landmarks=len(d['landmarks']), aws=True,
                  model_parameters=flat.MODEL_PARAMETERS, classifier_parameters=hier.CLASSIFIER_PARAMETERS, regressor_parameters=hier.REGRESSOR_PARAMETERS)
    family = f'IPv{version}'
    print(f'{family}: {len(X)} train, {len(d["y_test"])} test, {len(d["landmarks"])} landmarks.')
    return {
        'metricas.csv': results,
        'comparacion_temporal.csv': comparison,
        'predicciones.csv': predictions,
        'particion_targets.csv': [dict(family=family, **row) for row in d['audit']],
        'landmarks.csv': [dict(family=family, nodo_id=l, median_train_2026_12=float(m))
                          for l, m in zip(d['landmarks'], d['medians'])],
        'configuracion': config,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--familia', choices=['4','6','ambas'], default='ambas')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-ratio', type=float, default=.8)
    parser.add_argument('--min-rtt', type=int, default=1)
    parser.add_argument('--min-cobertura', type=float, default=0, help='Porcentaje mínimo sobre las cuatro instancias AWS (0-100).')
    parser.add_argument('--cobertura-emparejada', action='store_true')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if not 0 < args.train_ratio < 1 or not 1 <= args.min_rtt <= 4 or args.seed < 0:
        parser.error('Proporción entre 0 y 1, mínimo RTT entre 1 y 4 y semilla no negativa.')
    if not 0 <= args.min_cobertura <= 100 or args.bootstrap < 1:
        parser.error('Cobertura entre 0 y 100; bootstrap positivo.')
    flat = load_module('05_modelo_plano.py', 'temporal_flat')
    hier = load_module('06_modelo_jerarquico.py', 'temporal_hier')
    coverage = str(args.min_cobertura).removesuffix('.0')
    mode = '_em' if args.cobertura_emparejada else ''
    out = OUTPUT / f'min_cob_{coverage}{mode}_{args.seed}'
    combined = {name: [] for name in (
        'metricas.csv', 'comparacion_temporal.csv', 'predicciones.csv',
        'particion_targets.csv', 'landmarks.csv', 'ejecuciones.csv')}
    configurations = {}
    for version in (4, 6) if args.familia == 'ambas' else (int(args.familia),):
        tag = dict(family=f'IPv{version}', seed=args.seed, train_ratio=args.train_ratio,
                   min_rtt=args.min_rtt, min_cobertura=args.min_cobertura,
                   cobertura_emparejada=args.cobertura_emparejada, bootstrap=args.bootstrap)
        key = hashlib.sha256(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:20]
        tag = dict(experiment_id=key, **tag)
        try:
            result = run(version, args, flat, hier)
        except InsufficientData as exc:
            combined['ejecuciones.csv'].append(dict(**tag, status='insufficient_data', reason=str(exc)))
            configurations[key] = dict(**tag, status='insufficient_data', reason=str(exc))
            print(f'{tag}: {exc}')
            continue
        for name in combined:
            if name in result:
                combined[name].extend([{**row, **tag} for row in result[name]])
        configurations[key] = {**result['configuracion'], **tag, 'status':'ok'}
        combined['ejecuciones.csv'].append(dict(**tag, status='ok', reason=''))

    # No mezclar resultados antiguos sin identificador experimental.
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'configuracion.json'
    old_config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    for name in combined:
        path = out / name
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if 'experiment_id' not in (reader.fieldnames or []):
                    raise RuntimeError(f'Resultados antiguos en {path}. Muévelos antes de ejecutar esta versión.')
    for name, rows in combined.items():
        path = out / name
        previous = []
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as f:
                previous = [r for r in csv.DictReader(f) if r['experiment_id'] not in configurations]
        merged = previous + rows
        if merged:
            write_csv(path, merged)
        elif path.exists():
            path.unlink()
    old_config.update(configurations)
    config_path.write_text(json.dumps(old_config, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Resultados: {out}')


if __name__ == '__main__':
    main()
