#!/usr/bin/env python3
"""Modelo plano de geolocalización IP basado en Random Forest."""

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# Rutas
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PREPARATION_SCRIPT = SCRIPT_DIR / "04_preparar_experimentos.py"
BASE_OUTPUT_DIR = PROJECT_DIR / "Resultados" / "comparacion_modelos" / "modelo_plano"
OUTPUT_DIR = BASE_OUTPUT_DIR / "sin_aws"

# Configuración del modelo
RANDOM_SEED = 42
MODEL_PARAMETERS = {
    "n_estimators": 500,
    "max_features": 1.0,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def load_preparation_module():
    """Carga el módulo 04, cuyo nombre comienza por un número."""
    if not PREPARATION_SCRIPT.is_file():
        raise FileNotFoundError(f"No se encuentra {PREPARATION_SCRIPT}")

    spec = importlib.util.spec_from_file_location(
        "modulo_preparacion_experimentos", PREPARATION_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError("No se pudo cargar 04_preparar_experimentos.py")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "preparar_experimento"):
        raise AttributeError(
            "El módulo 04 no contiene preparar_experimento()."
        )
    return module


def latlon_to_xyz(coordinates):
    """Convierte latitud/longitud a coordenadas cartesianas unitarias."""
    lat = np.radians(coordinates[:, 0])
    lon = np.radians(coordinates[:, 1])
    return np.column_stack((
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ))


def xyz_to_latlon(vectors, fallback):
    """Normaliza vectores XYZ y los convierte a latitud/longitud."""
    vectors = np.asarray(vectors, dtype=float).copy()
    norms = np.linalg.norm(vectors, axis=1)
    invalid = (~np.isfinite(norms)) | (norms < 1e-12)

    fallback_norm = np.linalg.norm(fallback)
    if np.any(invalid):
        if not np.isfinite(fallback_norm) or fallback_norm < 1e-12:
            raise ValueError(
                "Una predicción XYZ tiene norma nula y no existe "
                "un vector de respaldo válido."
            )
        vectors[invalid] = fallback / fallback_norm

    norms = np.linalg.norm(vectors, axis=1)
    vectors /= norms[:, None]

    x, y = vectors[:, 0], vectors[:, 1]
    z = np.clip(vectors[:, 2], -1.0, 1.0)
    lat = np.degrees(np.arctan2(z, np.sqrt(x**2 + y**2)))
    lon = np.degrees(np.arctan2(y, x))
    return np.column_stack((lat, lon)), int(np.sum(invalid))


def haversine_km(y_true, y_pred):
    """Distancia geodésica Haversine entre coordenadas en grados."""
    radius = 6371.0088
    lat1, lon1 = np.radians(y_true[:, 0]), np.radians(y_true[:, 1])
    lat2, lon2 = np.radians(y_pred[:, 0]), np.radians(y_pred[:, 1])
    dlat, dlon = lat2 - lat1, lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    a = np.clip(a, 0.0, 1.0)
    return 2 * radius * np.arcsin(np.sqrt(a))


def calculate_metrics(y_true, y_pred):
    errors = haversine_km(y_true, y_pred)
    return {
        "n_targets_evaluacion": int(len(y_true)),
        "error_medio_km": float(np.mean(errors)),
        "error_mediano_km": float(np.median(errors)),
        "error_rmse_km": float(np.sqrt(np.mean(errors**2))),
        "error_p90_km": float(np.percentile(errors, 90)),
        "error_maximo_km": float(np.max(errors)),
        "mae_latitud_grados": float(
            mean_absolute_error(y_true[:, 0], y_pred[:, 0])
        ),
        "mae_longitud_grados": float(
            mean_absolute_error(y_true[:, 1], y_pred[:, 1])
        ),
        "rmse_latitud_grados": float(
            np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0]))
        ),
        "rmse_longitud_grados": float(
            np.sqrt(mean_squared_error(y_true[:, 1], y_pred[:, 1]))
        ),
    }


def save_predictions(family, metadata, y_true, y_pred):
    path = OUTPUT_DIR / f"predicciones_{family.lower()}.csv"
    errors = haversine_km(y_true, y_pred)
    fields = [
        "nodo_id", "ip", "latitude_real", "longitude_real",
        "latitude_predicha", "longitude_predicha", "error_km",
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item, real, pred, error in zip(metadata, y_true, y_pred, errors):
            writer.writerow({
                "nodo_id": item.get("nodo_id", ""),
                "ip": item.get("ip", ""),
                "latitude_real": f"{real[0]:.8f}",
                "longitude_real": f"{real[1]:.8f}",
                "latitude_predicha": f"{pred[0]:.8f}",
                "longitude_predicha": f"{pred[1]:.8f}",
                "error_km": f"{error:.6f}",
            })
    return path


def save_importance(family, landmark_ids, importances):
    path = OUTPUT_DIR / f"importancia_landmarks_{family.lower()}.csv"
    order = np.argsort(importances)[::-1]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["landmark_id", "importancia"])
        for index in order:
            writer.writerow([landmark_ids[index], f"{importances[index]:.10f}"])
    return path


def save_and_compare_target_ids(family, include_aws, target_ids_train, target_ids_test, seed):
    """Guarda los targets y los compara con la otra variante experimental."""

    current_variant = "con_aws" if include_aws else "sin_aws"
    other_variant = "sin_aws" if include_aws else "con_aws"

    audit_path = OUTPUT_DIR / f"targets_{family.lower()}.json"

    audit_data = {
        "familia": family,
        "variante": current_variant,
        "semilla": seed,
        "target_ids_train": target_ids_train,
        "target_ids_test": target_ids_test,
    }

    with audit_path.open("w", encoding="utf-8") as file:
        json.dump(audit_data, file, ensure_ascii=False, indent=4)

    other_path = (
        BASE_OUTPUT_DIR / str(seed)
        / other_variant / audit_path.name
    )

    if not other_path.is_file():
        print(
            f"\nAuditoría: todavía no existe la referencia de {other_variant}."
        )
        return audit_path

    with other_path.open("r", encoding="utf-8") as file:
        other_data = json.load(file)

    if other_data.get("familia") != family:
        raise ValueError("La familia de direcciones no coincide en la auditoría.")

    if other_data.get("semilla") != seed:
        raise ValueError("Las semillas no coinciden entre variantes.")

    train_match = set(target_ids_train) == set(other_data["target_ids_train"])
    test_match = set(target_ids_test) == set(other_data["target_ids_test"])

    if not train_match or not test_match:
        raise ValueError(
            "Los conjuntos de targets no coinciden entre las variantes "
            "con y sin AWS."
        )

    print("\nAuditoría de targets:")
    print("  Entrenamiento: conjuntos idénticos.")
    print("  Evaluación: conjuntos idénticos.")

    return audit_path


def train_and_evaluate(family, preparation_module, include_aws, seed):
    print(f"\n{'=' * 58}\nMODELO PLANO: {family}\n{'=' * 58}")

    data = preparation_module.preparar_experimento(
        family,
        train_ratio=0.80,
        seed=seed,
        include_aws=include_aws,
    )

    X_train = np.asarray(data["X_train"], dtype=float)
    X_test = np.asarray(data["X_test"], dtype=float)
    y_train = np.asarray(data["y_train"], dtype=float)
    y_test = np.asarray(data["y_test"], dtype=float)
    landmark_ids = list(data["landmark_ids"])
    medians = np.asarray(data["medianas_rtt"], dtype=float)
    metadata_test = data["targets_test"]
    target_ids_train = list(data["target_ids_train"])
    target_ids_test = list(data["target_ids_test"])

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("X_train y X_test deben ser matrices bidimensionales.")
    if X_train.shape[1] != X_test.shape[1] or X_train.shape[1] != len(landmark_ids):
        raise ValueError("No coincide el número de landmarks entre los datos.")
    if len(medians) != len(landmark_ids) or not np.all(np.isfinite(medians)):
        raise ValueError("Las medianas de imputación no están alineadas con los landmarks.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train e y_train tienen distinto número de muestras.")
    if len(X_test) != len(y_test) or len(X_test) != len(metadata_test):
        raise ValueError("X_test, y_test y metadatos no están alineados.")
    for name, array in (
        ("X_train", X_train), ("X_test", X_test),
        ("y_train", y_train), ("y_test", y_test),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contiene valores no finitos.")
    if len(target_ids_train) != len(X_train):
        raise ValueError(
            "Los identificadores de entrenamiento no están alineados con X_train."
        )
    if len(target_ids_test) != len(X_test):
        raise ValueError(
            "Los identificadores de evaluación no están alineados con X_test."
        )
    if len(set(target_ids_train)) != len(target_ids_train):
        raise ValueError("Hay identificadores duplicados en entrenamiento.")
    if len(set(target_ids_test)) != len(target_ids_test):
        raise ValueError("Hay identificadores duplicados en evaluación.")
    if set(target_ids_train) & set(target_ids_test):
        raise ValueError(
            "Hay targets compartidos entre entrenamiento y evaluación."
        )

    audit_path = save_and_compare_target_ids(
        family,
        include_aws,
        target_ids_train,
        target_ids_test,
        seed,
    )

    # Se predicen coordenadas XYZ para evitar la discontinuidad +/-180°.
    y_train_xyz = latlon_to_xyz(y_train)
    model_parameters = MODEL_PARAMETERS.copy()
    model_parameters["random_state"] = seed

    model = RandomForestRegressor(**model_parameters)
    model.fit(X_train, y_train_xyz)

    predicted_xyz = model.predict(X_test)
    y_pred, fallback_count = xyz_to_latlon(
        predicted_xyz, np.mean(y_train_xyz, axis=0)
    )
    metrics = calculate_metrics(y_test, y_pred)

    metrics.update({
        "familia": family,
        "modelo": "RandomForestRegressor",
        "n_landmarks": int(X_train.shape[1]),
        "landmarks_ripe": int(data["landmarks_ripe"]),
        "landmarks_aws": int(data["landmarks_aws"]),
        "include_aws": bool(include_aws),
        "n_targets_entrenamiento": int(len(X_train)),
        "semilla": seed,
        "representacion_salida": "coordenadas_cartesianas_unitarias_XYZ",
        "predicciones_con_vector_respaldo": fallback_count,
        "hiperparametros": model_parameters,
        "fecha_ejecucion_utc": datetime.now(timezone.utc).isoformat(),
    })

    model_path = OUTPUT_DIR / f"modelo_plano_{family.lower()}.joblib"
    joblib.dump({
        "modelo": model,
        "familia": family,
        "landmark_ids": landmark_ids,
        "medianas_rtt": medians,
        "target_ids_train": target_ids_train,
        "target_ids_test": target_ids_test,
        "include_aws": bool(include_aws),
        "preprocesamiento": {
            "metodo_imputacion": "mediana_por_landmark_calculada_solo_con_entrenamiento",
        },
        "parametros": model_parameters,
        "representacion_salida": "cartesiana_unitaria_xyz",
        "semilla": seed,
    }, model_path)

    predictions_path = save_predictions(
        family, metadata_test, y_test, y_pred
    )
    metrics_path = OUTPUT_DIR / f"metricas_{family.lower()}.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    importance_path = save_importance(
        family, landmark_ids, model.feature_importances_
    )

    print(f"Landmarks: {len(landmark_ids)}")
    print(f"Targets entrenamiento: {len(X_train)}")
    print(f"Targets evaluación: {len(X_test)}")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print("\nMétricas sobre evaluación:")
    print(f"  Error medio:   {metrics['error_medio_km']:.2f} km")
    print(f"  Error mediano: {metrics['error_mediano_km']:.2f} km")
    print(f"  RMSE:          {metrics['error_rmse_km']:.2f} km")
    print(f"  Percentil 90:  {metrics['error_p90_km']:.2f} km")
    print(f"  Error máximo:  {metrics['error_maximo_km']:.2f} km")
    print(f"  {audit_path}")
    print("\nFicheros:")
    print(f"  {model_path}")
    print(f"  {predictions_path}")
    print(f"  {metrics_path}")
    print(f"  {importance_path}")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa el modelo plano de geolocalización IP."
    )
    parser.add_argument(
        "--aws",
        action="store_true",
        help="Incluye los landmarks AWS además de los landmarks RIPE Atlas.",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=RANDOM_SEED,
        help="Semilla aleatoria utilizada en la partición y el entrenamiento."
    )
    args = parser.parse_args(argv)
    seed = args.semilla

    if not 0 <= seed <= 2**32 - 1:
        parser.error("La semilla debe estar entre 0 y 2**32 - 1.")

    global OUTPUT_DIR
    variant = "con_aws" if args.aws else "sin_aws"
    OUTPUT_DIR = BASE_OUTPUT_DIR / str(seed) / variant
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Variante seleccionada: {variant}")
    preparation_module = load_preparation_module()
    results = []

    for family in ("IPv4", "IPv6"):
        try:
            results.append(
                train_and_evaluate(family, preparation_module, args.aws, seed)
            )
        except Exception as error:
            print(f"\nERROR en {family}: {type(error).__name__}: {error}")

    if results:
        summary_path = OUTPUT_DIR / "resumen_metricas.csv"
        fields = [
            "familia", "modelo", "n_landmarks",
            "n_targets_entrenamiento", "n_targets_evaluacion",
            "error_medio_km", "error_mediano_km", "error_rmse_km",
            "error_p90_km", "error_maximo_km",
        ]
        with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for result in results:
                writer.writerow({key: result.get(key, "") for key in fields})
        print(f"\nResumen global: {summary_path}")
    else:
        print("\nNo se ha completado ningún experimento.")


if __name__ == "__main__":
    main()
