#!/usr/bin/env python3
"""
Experimentos de cantidad y selección de landmarks para geolocalización IP.

Estrategias:
  - aleatoria: subconjunto aleatorio del tamaño inicial.
  - geografica: subconjunto regionalmente equilibrado y espacialmente diverso.
  - proximidad_a: landmarks a <= radio_km del target real (oráculo retrospectivo).
  - proximidad_b: estimación global inicial y selección local alrededor de ella.
  - completo: todos los landmarks disponibles.

Las variantes A/B entrenan un Random Forest independiente por target evaluado.
Los targets train/test se fijan una sola vez mediante el módulo 04 y se reutilizan
en todas las estrategias. La imputación se calcula exclusivamente con train.

El coste se expresa en ejecuciones válidas únicas por pareja landmark-target.
"""

import argparse
import csv
import importlib.util
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PREPARATION_SCRIPT = SCRIPT_DIR / "04_preparar_experimentos.py"
MODEL_SCRIPT = SCRIPT_DIR / "05_modelo_plano.py"
PROCESSED_DIR = PROJECT_DIR / "Datos" / "procesados"
NODES_FILE = PROCESSED_DIR / "nodos.csv"
DB_FILE = PROCESSED_DIR / "mediciones.db"
RESULTS_BASE = PROJECT_DIR / "Resultados" / "experimentos_landmarks"

SEED = 42
TRAIN_RATIO = 0.80
DEFAULT_INITIAL_PERCENT = 30
DEFAULT_RADIUS_KM = 300.0
REGIONS = (
    "North America", "South America", "Europe", "Middle East",
    "Africa", "Asia-Pacific", "Australia", "New Zealand",
)

# Los CSV de mediciones AWS identifican el origen mediante el hostname privado
# de EC2. nodos.csv, en cambio, utiliza identificadores lógicos AWS_*.
AWS_HOST_TO_NODE = {
    "ip-172-31-13-198": "AWS_DE",
    "ip-172-31-30-39": "AWS_US",
    "ip-172-31-38-221": "AWS_NZ",
    "ip-172-31-42-48": "AWS_ES",
}


def load_module(path, name):
    if not path.is_file():
        raise FileNotFoundError(f"No se encuentra {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_landmark_metadata(prep, family, include_aws):
    """
    Carga metadatos geográficos desde nodos.csv.

    Para AWS, conserva como clave el identificador utilizado por la matriz y
    los CSV de mediciones (hostname EC2), pero obtiene las coordenadas mediante
    el identificador lógico AWS_* registrado en nodos.csv.
    """
    available_ripe, _ = prep.load_nodes(family)
    aws_ids = prep.load_aws_landmarks(family) if include_aws else []
    wanted = set(available_ripe) | set(aws_ids)

    # Traducción de los identificadores de medición a los de nodos.csv.
    logical_ids = {
        node_id: AWS_HOST_TO_NODE.get(node_id, node_id)
        for node_id in wanted
    }
    wanted_logical = set(logical_ids.values())

    logical_metadata = {}
    with NODES_FILE.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if prep.normalize_family(row.get("familia")) != family:
                continue
            logical_id = (row.get("nodo_id") or "").strip()
            if logical_id not in wanted_logical:
                continue
            lat = prep.parse_float(row.get("latitude"))
            lon = prep.parse_float(row.get("longitude"))
            if lat is None or lon is None:
                continue
            logical_metadata[logical_id] = {
                "nodo_id_logico": logical_id,
                "latitude": lat,
                "longitude": lon,
                "region": (row.get("region") or "").strip(),
                "origen": (row.get("origen") or "").strip(),
                "country": (row.get("country") or "").strip(),
                "city": (row.get("city") or "").strip(),
            }

    metadata = {}
    missing = []
    for measurement_id, logical_id in logical_ids.items():
        if logical_id not in logical_metadata:
            missing.append(f"{measurement_id} -> {logical_id}")
            continue
        metadata[measurement_id] = {
            **logical_metadata[logical_id],
            # ID real de la fila de la matriz y de los CSV de mediciones.
            "nodo_id": measurement_id,
        }

    if missing:
        raise ValueError(
            "Faltan coordenadas de landmarks en nodos.csv: "
            + ", ".join(sorted(missing)[:20])
        )
    return metadata


def haversine_one(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def distances_to_point(landmark_ids, metadata, lat, lon):
    return {
        node: haversine_one(metadata[node]["latitude"], metadata[node]["longitude"], lat, lon)
        for node in landmark_ids
    }


def farthest_first(candidates, metadata, count, rng):
    """Selección espacial diversa mediante maximin geográfico."""
    if count >= len(candidates):
        return list(candidates)
    if count <= 0:
        return []
    first = candidates[int(rng.integers(0, len(candidates)))]
    chosen = [first]
    remaining = set(candidates) - {first}
    while len(chosen) < count:
        best, best_distance = None, -1.0
        for node in sorted(remaining):
            m = metadata[node]
            nearest = min(
                haversine_one(m["latitude"], m["longitude"],
                              metadata[c]["latitude"], metadata[c]["longitude"])
                for c in chosen
            )
            if nearest > best_distance:
                best, best_distance = node, nearest
        chosen.append(best)
        remaining.remove(best)
    return chosen


def geographic_selection(landmark_ids, metadata, count, seed):
    """
    Selecciona landmarks distribuidos entre las ocho regiones definidas.
    Dentro de cada región aplica el criterio maximin espacial.
    """
    rng = np.random.default_rng(seed)

    groups = {region: [] for region in REGIONS}

    for node in landmark_ids:
        region = metadata[node]["region"]

        if region not in REGIONS:
            raise ValueError(
                f"El landmark {node} tiene una región no reconocida: "
                f"'{region}'."
            )

        groups[region].append(node)

    available_regions = [
        region for region in REGIONS if groups[region]
    ]

    if not available_regions:
        raise ValueError(
            "No hay landmarks pertenecientes a ninguna región reconocida."
        )

    if count < len(available_regions):
        raise ValueError(
            f"Se solicitan {count} landmarks, pero existen "
            f"{len(available_regions)} regiones con landmarks. "
            "No es posible representar todas las regiones."
        )

    quotas = {
        region: 0 for region in REGIONS
    }

    remaining = count

    # Primera distribución: un landmark por región disponible.
    for region in available_regions:
        quotas[region] = 1
        remaining -= 1

    # Distribución de los landmarks restantes mediante cuotas equilibradas.
    while remaining > 0:
        eligible = [
            region for region in available_regions
            if quotas[region] < len(groups[region])
        ]

        if not eligible:
            break

        for region in eligible:
            if remaining == 0:
                break

            quotas[region] += 1
            remaining -= 1

    selected = []

    for region in REGIONS:
        if quotas[region] > 0:
            selected.extend(
                farthest_first(
                    groups[region],
                    metadata,
                    quotas[region],
                    rng
                )
            )

    return selected


def make_split(prep, family, include_aws, seed):
    """La llamada única al módulo 04 fija los targets comunes."""
    return prep.preparar_experimento(
        family,
        train_ratio=TRAIN_RATIO,
        seed=seed,
        include_aws=include_aws
    )


def prepare_subset(prep, matrix, train_targets, test_targets, landmark_ids):
    """Filtra landmarks sin RTT train e imputa, sin descartar targets."""
    Xtr, ytr, mtr = prep.build_samples(train_targets, matrix, landmark_ids)
    Xte, yte, mte = prep.build_samples(test_targets, matrix, landmark_ids)
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    valid_cols = np.any(np.isfinite(Xtr), axis=0)
    kept = [n for n, ok in zip(landmark_ids, valid_cols) if ok]
    Xtr, Xte = Xtr[:, valid_cols], Xte[:, valid_cols]
    if not kept:
        return None
    medians = np.nanmedian(Xtr, axis=0)
    if not np.all(np.isfinite(medians)):
        raise ValueError("Mediana no finita tras filtrar landmarks sin RTT train.")

    def impute(a):
        a = a.copy()
        rows, cols = np.where(~np.isfinite(a))
        a[rows, cols] = medians[cols]
        return a

    return {
        "X_train": impute(Xtr), "X_test": impute(Xte),
        "y_train": np.asarray(ytr, float), "y_test": np.asarray(yte, float),
        "train_meta": mtr, "test_meta": mte,
        "landmarks": kept, "medians": medians,
        "train_all_missing": int(np.sum(~np.any(np.isfinite(Xtr), axis=1))),
        "test_all_missing": int(np.sum(~np.any(np.isfinite(Xte), axis=1))),
    }


def fit_predict(model_module, dataset):
    model = RandomForestRegressor(**model_module.MODEL_PARAMETERS)
    yxyz = model_module.latlon_to_xyz(dataset["y_train"])
    model.fit(dataset["X_train"], yxyz)
    pred_xyz = model.predict(dataset["X_test"])
    pred, fallback = model_module.xyz_to_latlon(
        pred_xyz, np.mean(yxyz, axis=0)
    )
    return pred, fallback, model


def local_predict(prep, model_module, matrix, train_targets, test_targets,
                  candidate_landmarks, metadata, centers, radius):
    predictions, used_counts, all_missing = [], [], 0
    y_true = np.asarray([[t["latitude"], t["longitude"]] for t in test_targets])
    for target, center in zip(test_targets, centers):
        distances = distances_to_point(
            candidate_landmarks, metadata, float(center[0]), float(center[1])
        )
        local = [n for n in candidate_landmarks if distances[n] <= radius]
        if not local:
            local = [min(distances, key=distances.get)]
        ds = prepare_subset(prep, matrix, train_targets, [target], local)
        if ds is None:
            predictions.append([np.nan, np.nan])
            used_counts.append(0)
            all_missing += 1
            continue
        model = RandomForestRegressor(**model_module.MODEL_PARAMETERS)
        yxyz = model_module.latlon_to_xyz(ds["y_train"])
        model.fit(ds["X_train"], yxyz)
        pred_xyz = model.predict(ds["X_test"])
        pred, _ = model_module.xyz_to_latlon(pred_xyz, np.mean(yxyz, axis=0))
        predictions.append(pred[0])
        used_counts.append(len(ds["landmarks"]))
        all_missing += ds["test_all_missing"]
    return y_true, np.asarray(predictions), used_counts, all_missing


def measurement_cost(family, include_aws, selected_pairs):
    """
    Cuenta ejecuciones RIPE únicas por (measurement_id, probe_id, timestamp)
    y ejecuciones AWS por fila. selected_pairs: (ID_landmark, target_ip).

    Los IDs AWS de selected_pairs son hostnames EC2, igual que nodo_aws en
    los CSV; por ello no se traducen en esta función.
    """
    pair_set = set(selected_pairs)
    ripe_count = 0
    if pair_set and DB_FILE.is_file():
        conn = sqlite3.connect(DB_FILE)
        try:
            rows = conn.execute("""
                SELECT source_node_id, target_ip, measurement_id, probe_id,
                    timestamp, valid_rtt, rtt_avg_ms
                FROM mediciones
                WHERE family = ?
                AND lower(valid_rtt) IN ('true','1','yes')
                AND lower(measurement_status) IN ('ongoing', 'stopped')
            """, (family,)).fetchall()
            seen = set()
            for source, target_ip, mid, probe, timestamp, valid, rtt in rows:
                if (source, target_ip) not in pair_set:
                    continue
                try:
                    value = float(rtt)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(value) or value < 0 or not timestamp:
                    continue
                seen.add((source, target_ip, str(mid), str(probe), str(timestamp)))
            ripe_count = len(seen)
        finally:
            conn.close()

    aws_count = 0
    if include_aws:
        aws_files = sorted(PROCESSED_DIR.glob("mediciones_AWS_*.csv"))
        for path in aws_files:
            with path.open("r", newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if (row.get("familia") or "").strip().lower() != family.lower():
                        continue
                    pair = ((row.get("nodo_aws") or "").strip(),
                            (row.get("target_ip") or "").strip())
                    if pair not in pair_set:
                        continue
                    try:
                        rtt = float(row.get("rtt_avg_ms", ""))
                    except (TypeError, ValueError):
                        continue
                    if (math.isfinite(rtt) and rtt >= 0
                            and (row.get("estado") or "").strip().lower() == "respuesta"):
                        aws_count += 1
    return {
        "ejecuciones_ripe": ripe_count,
        "ejecuciones_aws": aws_count,
        "ejecuciones_totales": ripe_count + aws_count,
        "parejas_con_mediciones_solicitadas": len(pair_set),
    }


def pair_union(landmarks, targets):
    return {(node, target["ip"]) for node in landmarks for target in targets}


def evaluate_global(strategy, prep, model_module, family, include_aws,
                    data, matrix, landmark_ids, output_dir):
    ds = prepare_subset(prep, matrix, data["targets_train"], data["targets_test"], landmark_ids)
    if ds is None:
        raise ValueError(f"{strategy}: ningún landmark utilizable.")
    pred, fallback, model = fit_predict(model_module, ds)
    metrics = model_module.calculate_metrics(ds["y_test"], pred)
    pairs = pair_union(ds["landmarks"], data["targets_train"] + data["targets_test"])
    cost = measurement_cost(family, include_aws, pairs)
    metrics.update({
        "familia": family, "estrategia": strategy, "include_aws": include_aws,
        "n_landmarks": len(ds["landmarks"]),
        "landmarks_ids": ds["landmarks"],
        "n_targets_entrenamiento": len(ds["y_train"]),
        "n_targets_evaluacion": len(ds["y_test"]),
        "targets_train_totalmente_imputados": ds["train_all_missing"],
        "targets_test_totalmente_imputados": ds["test_all_missing"],
        "predicciones_vector_respaldo": fallback,
        **cost,
    })
    joblib.dump({
        "modelo": model, "landmark_ids": ds["landmarks"],
        "medianas_rtt": ds["medians"], "familia": family,
        "estrategia": strategy,
    }, output_dir / f"modelo_{family.lower()}_{strategy}.joblib")
    return metrics, ds, pred


def run_family(prep, model_module, family, include_aws, percent, radius, seed, output_dir):
    print(f"\n{'='*68}\nMÓDULO 07 | {family} | {'con AWS' if include_aws else 'sin AWS'}\n{'='*68}")
    data = make_split(prep, family, include_aws, seed)
    matrix, matrix_targets = prep.load_matrix(family)
    metadata = load_landmark_metadata(prep, family, include_aws)
    candidates = [n for n in matrix if n in metadata]
    if not candidates:
        raise ValueError("No hay landmarks con metadatos y filas en la matriz.")
    n_initial = max(1, min(len(candidates), int(math.ceil(len(candidates) * percent / 100))))
    rng = np.random.default_rng(seed)
    random_set = sorted(rng.choice(candidates, size=n_initial, replace=False).tolist())
    geo_set = geographic_selection(candidates, metadata, n_initial, seed)
    full_set = candidates[:]

    records = []

    for strategy, selected in (
        ("aleatoria", random_set),
        ("geografica", geo_set),
        ("completo", full_set),
    ):
        metrics, ds, pred = evaluate_global(
            strategy, prep, model_module, family, include_aws, data,
            matrix, selected, output_dir
        )
        records.append(metrics)
        print(f"{strategy}: {metrics['error_medio_km']:.2f} km; "
              f"{metrics['n_landmarks']} landmarks; "
              f"{metrics['ejecuciones_totales']} ejecuciones")

    # La estimación inicial de proximidad B utiliza el conjunto geográfico común.
    base = prepare_subset(prep, matrix, data["targets_train"], data["targets_test"], geo_set)
    if base is None:
        raise ValueError("No se pudo construir la estimación inicial para proximidad B.")
    initial_pred, _, _ = fit_predict(model_module, base)

    for strategy, centers in (
        ("proximidad_a", np.asarray([[t["latitude"], t["longitude"]] for t in data["targets_test"]])),
        ("proximidad_b", initial_pred),
    ):
        y_true, y_pred, local_counts, all_missing = local_predict(
            prep, model_module, matrix, data["targets_train"], data["targets_test"],
            candidates, metadata, centers, radius
        )
        valid = np.all(np.isfinite(y_pred), axis=1)
        if not np.any(valid):
            raise ValueError(f"{strategy}: ningún target pudo recibir predicción.")
        metrics = model_module.calculate_metrics(y_true[valid], y_pred[valid])
        local_pairs = set()
        for target, center in zip(data["targets_test"], centers):
            distances = distances_to_point(candidates, metadata, float(center[0]), float(center[1]))
            local = [n for n in candidates if distances[n] <= radius]
            if not local:
                local = [min(distances, key=distances.get)]
            for node in local:
                for train_target in data["targets_train"]:
                    local_pairs.add((node, train_target["ip"]))
                local_pairs.add((node, target["ip"]))
        if strategy == "proximidad_b":
            local_pairs |= pair_union(base["landmarks"], data["targets_train"] + data["targets_test"])
        cost = measurement_cost(family, include_aws, local_pairs)
        metrics.update({
            "familia": family, "estrategia": strategy, "include_aws": include_aws,
            "radio_km": radius, "n_targets_evaluacion": int(np.sum(valid)),
            "n_targets_sin_prediccion": int(np.sum(~valid)),
            "landmarks_locales_media": float(np.mean(local_counts)),
            "targets_totalmente_imputados_o_sin_landmarks": int(all_missing),
            "porcentaje_inicial": percent if strategy == "proximidad_b" else None,
            **cost,
        })
        records.append(metrics)
        print(f"{strategy}: {metrics['error_medio_km']:.2f} km; "
              f"{metrics['n_targets_evaluacion']} targets; "
              f"{metrics['ejecuciones_totales']} ejecuciones")

    return {
        "familia": family,
        "targets_train": data["target_ids_train"],
        "targets_test": data["target_ids_test"],
        "resultados": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Experimentos de cantidad y selección de landmarks."
    )
    parser.add_argument("--aws", action="store_true",
                        help="Incluye landmarks AWS.")
    parser.add_argument("--porcentaje-inicial", type=int,
                        default=DEFAULT_INITIAL_PERCENT)
    parser.add_argument("--radio-km", type=float,
                        default=DEFAULT_RADIUS_KM)
    parser.add_argument("--semilla", type=int, default=SEED)

    args = parser.parse_args()

    if not 1 <= args.porcentaje_inicial <= 100:
        parser.error("--porcentaje-inicial debe estar entre 1 y 100.")
    if not math.isfinite(args.radio_km) or args.radio_km <= 0:
        parser.error("--radio-km debe ser positivo.")

    prep = load_module(PREPARATION_SCRIPT, "modulo_preparacion_07")
    model = load_module(MODEL_SCRIPT, "modulo_modelo_plano_07")

    radio_text = str(int(args.radio_km)) if args.radio_km.is_integer() else repr(args.radio_km)
    experiment_dir = RESULTS_BASE / f"p_{args.porcentaje_inicial}_r_{radio_text}_{args.semilla}"
    output_dir = experiment_dir / ("con_aws" if args.aws else "sin_aws")
    output_dir.mkdir(parents=True, exist_ok=True)

    resultados_familias = {}
    todos_los_resultados = []

    for family in ("IPv4", "IPv6"):
        try:
            resultado = run_family(
                prep, model, family, args.aws,
                args.porcentaje_inicial, args.radio_km, args.semilla, output_dir
            )

            resultados_familias[family] = {
                "targets_train": resultado["targets_train"],
                "targets_test": resultado["targets_test"],
                "resultados": resultado["resultados"],
            }

            todos_los_resultados.extend(resultado["resultados"])

        except Exception as exc:
            print(
                f"ERROR en {family}: "
                f"{type(exc).__name__}: {exc}"
            )

    if not todos_los_resultados:
        print("No se han obtenido resultados.")
        return

    payload = {
        "include_aws": args.aws,
        "semilla": args.semilla,
        "porcentaje_inicial": args.porcentaje_inicial,
        "radio_km": args.radio_km,
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "familias": resultados_familias,
    }

    with (output_dir / "metricas_experimentos.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    fields = sorted({
        key
        for row in todos_los_resultados
        for key in row
    })

    with (output_dir / "resumen_experimentos.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(todos_los_resultados)

    print("\n" + "=" * 68)
    print("RESUMEN GLOBAL DE EXPERIMENTOS")
    print("=" * 68)
    print(f"Resultados guardados en: {output_dir}")
    print(f"Experimentos registrados: {len(todos_los_resultados)}")


if __name__ == "__main__":
    main()
