#!/usr/bin/env python3
"""Modelo jerárquico de geolocalización IP basado en Random Forest."""

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error


# ============================================================
# CONFIGURACIÓN
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PREPARATION_SCRIPT = SCRIPT_DIR / "04_preparar_experimentos.py"
REGIONS_FILE = PROJECT_DIR / "Datos" / "originales" / "regiones.json"
CITY_NORMALIZATION_FILE = (
    PROJECT_DIR / "Datos" / "procesados" / "ciudades_normalizadas.csv"
)

BASE_OUTPUT_DIR = (
    PROJECT_DIR / "Resultados" / "comparacion_modelos" / "modelo_jerarquico"
)
OUTPUT_DIR = BASE_OUTPUT_DIR / "sin_aws" / "region"

RANDOM_SEED = 42

CLASSIFIER_PARAMETERS = {
    "n_estimators": 500,
    "max_features": 1.0,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

REGRESSOR_PARAMETERS = {
    "n_estimators": 500,
    "max_features": 1.0,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

LEVEL_DIRECTORIES = {
    0: "region",
    1: "pais",
    2: "ciudad",
}


# ============================================================
# CARGA DE MÓDULOS Y ETIQUETAS
# ============================================================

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


def load_region_mapping():
    """Construye la correspondencia código de país -> región desde regiones.json."""
    if not REGIONS_FILE.is_file():
        raise FileNotFoundError(f"No se encuentra {REGIONS_FILE}")

    with REGIONS_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    regions = config.get("regions")
    aliases = config.get("country_name_aliases", {})
    if not isinstance(regions, dict) or len(regions) != 8:
        raise ValueError(
            "regiones.json debe contener exactamente las ocho regiones previstas."
        )

    country_to_region = {}
    for region, countries in regions.items():
        for country_code in countries:
            code = str(country_code).strip().upper()
            if code in country_to_region:
                raise ValueError(
                    f"El país {code} aparece en más de una región."
                )
            country_to_region[code] = region

    normalized_aliases = {
        str(name).strip().upper(): str(code).strip().upper()
        for name, code in aliases.items()
    }
    return country_to_region, normalized_aliases, list(regions.keys())

def load_city_mapping():
    """Carga la correspondencia país-ciudad original-ciudad normalizada."""
    if not CITY_NORMALIZATION_FILE.is_file():
        raise FileNotFoundError(
            f"No se encuentra {CITY_NORMALIZATION_FILE}"
        )

    mapping = {}

    with CITY_NORMALIZATION_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        required = {"country", "city_original", "city_normalizada"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "El CSV de normalización debe contener las columnas: "
                "country, city_original, city_normalizada."
            )

        for row_number, row in enumerate(reader, start=2):
            country = (row["country"] or "").strip().upper()
            original = (row["city_original"] or "").strip()
            normalized = (row["city_normalizada"] or "").strip()

            if not country or not original or not normalized:
                raise ValueError(
                    f"Hay campos vacíos en la fila {row_number} "
                    "del CSV de normalización."
                )

            key = (country, original)

            if key in mapping:
                raise ValueError(
                    f"Correspondencia duplicada en la fila {row_number}: "
                    f"{country} | {original}"
                )

            mapping[key] = normalized

    return mapping


def normalize_country(value, aliases):
    """Normaliza códigos ISO-2 y alias de nombres de países."""
    country = str(value or "").strip().upper()
    if not country:
        return None
    return aliases.get(country, country)


def build_labels(
    metadata, country_to_region, aliases, expected_regions,
    city_mapping
):
    """Obtiene etiquetas jerárquicas aplicando la normalización de ciudades."""
    regions, countries, cities = [], [], []

    for index, item in enumerate(metadata):
        country = normalize_country(item.get("country"), aliases)
        city = str(item.get("city") or "").strip()

        if country not in country_to_region:
            raise ValueError(
                "País ausente o no reconocido en regiones.json para "
                f"el target {item.get('nodo_id', index)}: "
                f"{item.get('country')!r}"
            )

        if not city:
            raise ValueError(
                f"Ciudad ausente para el target {item.get('nodo_id', index)}."
            )

        # Normalización mediante país y nombre original.
        city = city_mapping.get((country, city), city)

        region = country_to_region[country]
        if region not in expected_regions:
            raise ValueError(f"Región no contemplada: {region}")

        regions.append(region)
        countries.append(country)
        cities.append(city)

    return (
        np.asarray(regions, dtype=object),
        np.asarray(countries, dtype=object),
        np.asarray(cities, dtype=object),
    )


# ============================================================
# FUNCIONES GEOGRÁFICAS Y MÉTRICAS
# ============================================================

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


def calculate_coordinate_metrics(y_true, y_pred):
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


# ============================================================
# CLASIFICADORES JERÁRQUICOS
# ============================================================

def fit_classifier_or_constant(X, labels, seed=None):
    """Entrena un Random Forest o conserva una única clase si solo existe una."""
    labels = np.asarray(labels, dtype=object)
    classes = np.unique(labels)

    if len(classes) == 0:
        raise ValueError("No hay etiquetas para entrenar un clasificador.")

    if len(classes) == 1:
        return {"tipo": "constante", "valor": str(classes[0])}

    parameters = CLASSIFIER_PARAMETERS.copy()
    if seed is not None:
        parameters["random_state"] = seed
    model = RandomForestClassifier(**parameters)
    model.fit(X, labels)
    return {"tipo": "random_forest", "modelo": model}


def predict_classifier(model_info, X):
    if model_info["tipo"] == "constante":
        return np.full(len(X), model_info["valor"], dtype=object)
    return model_info["modelo"].predict(X).astype(object)


def summarize_class_distribution(labels):
    """Resume el número de muestras disponible para cada clase."""
    labels = np.asarray(labels, dtype=object)
    if len(labels) == 0:
        return {
            "n_muestras": 0,
            "n_clases": 0,
            "clases_una_muestra": 0,
            "proporcion_clases_una_muestra": 0.0,
            "muestras_minimas_por_clase": 0,
            "muestras_mediana_por_clase": 0.0,
            "muestras_maximas_por_clase": 0,
            "ratio_clases_muestras": 0.0,
            "warning_clases_numerosas": False,
        }, {}

    _, counts = np.unique(labels, return_counts=True)
    n_samples = int(len(labels))
    n_classes = int(len(counts))
    singleton_count = int(np.sum(counts == 1))
    ratio = n_classes / n_samples

    summary = {
        "n_muestras": n_samples,
        "n_clases": n_classes,
        "clases_una_muestra": singleton_count,
        "proporcion_clases_una_muestra": singleton_count / n_classes,
        "muestras_minimas_por_clase": int(np.min(counts)),
        "muestras_mediana_por_clase": float(np.median(counts)),
        "muestras_maximas_por_clase": int(np.max(counts)),
        "ratio_clases_muestras": float(ratio),
        "warning_clases_numerosas": bool(n_classes > 0.5 * n_samples),
    }
    distribution = {
        str(label): int(count)
        for label, count in zip(np.unique(labels), counts)
    }
    return summary, distribution


def save_training_diagnostics(
    family, include_aws, level, regions_train, countries_train, cities_train
):
    """Guarda distribuciones y diagnósticos de los clasificadores de train."""
    variant = "con_aws" if include_aws else "sin_aws"
    distribution_rows = []
    classifier_rows = []

    def add_distribution(label_level, labels):
        summary, distribution = summarize_class_distribution(labels)
        total = summary["n_muestras"]
        for label, count in sorted(distribution.items()):
            distribution_rows.append({
                "familia": family,
                "variante": variant,
                "nivel_modelo": level,
                "particion": "entrenamiento",
                "nivel_etiqueta": label_level,
                "etiqueta": label,
                "n_targets": count,
                "proporcion_targets": count / total if total else 0.0,
            })

    def add_classifier(classifier_level, parent, labels):
        summary, _ = summarize_class_distribution(labels)
        row = {
            "familia": family,
            "variante": variant,
            "nivel_modelo": level,
            "nivel_clasificador": classifier_level,
            "clasificador_padre": parent,
            **summary,
        }
        classifier_rows.append(row)
        if summary["warning_clases_numerosas"]:
            print(
                "DIAGNÓSTICO: posible warning de clasificación | "
                f"familia={family} | nivel={classifier_level} | "
                f"padre={parent} | muestras={summary['n_muestras']} | "
                f"clases={summary['n_clases']} | "
                f"ratio={summary['ratio_clases_muestras']:.3f}"
            )

    add_distribution("region", regions_train)
    if level >= 1:
        add_distribution("pais", countries_train)
    if level >= 2:
        # Se combina país y ciudad para que nombres de ciudad repetidos
        # en países distintos no se contabilicen como una misma clase.
        country_city = [
            f"{country}|{city}"
            for country, city in zip(countries_train, cities_train)
        ]
        add_distribution("pais_ciudad", country_city)

    add_classifier("region", "global", regions_train)
    if level >= 1:
        for region in np.unique(regions_train):
            mask = regions_train == region
            add_classifier("pais", str(region), countries_train[mask])
    if level >= 2:
        for country in np.unique(countries_train):
            mask = countries_train == country
            add_classifier("ciudad", str(country), cities_train[mask])

    distribution_path = OUTPUT_DIR / f"diagnostico_distribucion.csv"
    classifier_path = OUTPUT_DIR / f"diagnostico_clasificadores.csv"

    distribution_fields = [
        "familia", "variante", "nivel_modelo", "particion",
        "nivel_etiqueta", "etiqueta", "n_targets", "proporcion_targets",
    ]
    classifier_fields = [
        "familia", "variante", "nivel_modelo", "nivel_clasificador",
        "clasificador_padre", "n_muestras", "n_clases",
        "clases_una_muestra", "proporcion_clases_una_muestra",
        "muestras_minimas_por_clase", "muestras_mediana_por_clase",
        "muestras_maximas_por_clase", "ratio_clases_muestras",
        "warning_clases_numerosas",
    ]

    for path, fields, rows in (
        (distribution_path, distribution_fields, distribution_rows),
        (classifier_path, classifier_fields, classifier_rows),
    ):
        write_header = not path.exists() or path.stat().st_size == 0

        with path.open("a", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)

            if write_header:
                writer.writeheader()

            writer.writerows(rows)

    return distribution_path, classifier_path


def train_hierarchical_classifiers(
    X_train, regions_train, countries_train, cities_train, level, seed=None
):
    """Entrena solo los niveles solicitados, condicionados por etiquetas reales de train."""
    region_model = fit_classifier_or_constant(X_train, regions_train, seed)

    country_models = {}
    if level >= 1:
        for region in np.unique(regions_train):
            mask = regions_train == region
            country_models[str(region)] = fit_classifier_or_constant(
                X_train[mask], countries_train[mask], seed
            )

    city_models = {}
    if level >= 2:
        for country in np.unique(countries_train):
            mask = countries_train == country
            city_models[str(country)] = fit_classifier_or_constant(
                X_train[mask], cities_train[mask], seed
            )

    return region_model, country_models, city_models


def predict_hierarchy(
    X_test, level, region_model, country_models, city_models
):
    """Predice cada nivel usando exclusivamente la predicción del nivel anterior."""
    region_pred = predict_classifier(region_model, X_test)
    country_pred = np.full(len(X_test), "", dtype=object)
    city_pred = np.full(len(X_test), "", dtype=object)

    if level >= 1:
        for region in np.unique(region_pred):
            indices = np.flatnonzero(region_pred == region)
            model_info = country_models.get(str(region))
            if model_info is None:
                continue
            country_pred[indices] = predict_classifier(
                model_info, X_test[indices]
            )

    if level >= 2:
        valid_countries = np.unique(country_pred[country_pred != ""])
        for country in valid_countries:
            indices = np.flatnonzero(country_pred == country)
            model_info = city_models.get(str(country))
            if model_info is None:
                continue
            city_pred[indices] = predict_classifier(
                model_info, X_test[indices]
            )

    return region_pred, country_pred, city_pred


# ============================================================
# REGRESORES GEOGRÁFICOS REGIONALES
# ============================================================

def train_regional_regressors(X_train, y_train, regions_train, seed=None):
    """Entrena un regresor XYZ independiente para cada región real de train."""
    y_train_xyz = latlon_to_xyz(y_train)
    regressors = {}

    for region in np.unique(regions_train):
        mask = regions_train == region
        parameters = REGRESSOR_PARAMETERS.copy()
        if seed is not None:
            parameters["random_state"] = seed
        model = RandomForestRegressor(**parameters)
        model.fit(X_train[mask], y_train_xyz[mask])
        regressors[str(region)] = {
            "modelo": model,
            "fallback": np.mean(y_train_xyz[mask], axis=0),
            "n_muestras": int(np.sum(mask)),
        }

    return regressors


def predict_regional_coordinates(X_test, predicted_regions, regressors):
    predicted_xyz = np.zeros((len(X_test), 3), dtype=float)
    fallback_count = 0

    for region in np.unique(predicted_regions):
        indices = np.flatnonzero(predicted_regions == region)
        regional = regressors.get(str(region))
        if regional is None:
            raise ValueError(
                f"No existe regresor entrenado para la región predicha {region!r}."
            )

        predicted_xyz[indices] = regional["modelo"].predict(X_test[indices])

    fallback = np.mean(
        np.vstack([item["fallback"] for item in regressors.values()]),
        axis=0,
    )
    predictions, fallback_count = xyz_to_latlon(predicted_xyz, fallback)
    return predictions, fallback_count


# ============================================================
# AUDITORÍA DE TARGETS
# ============================================================

def save_and_compare_target_ids(
    family, include_aws, target_ids_train, target_ids_test, seed
):
    """Guarda los targets y los compara con la otra variante experimental."""
    current_variant = "con_aws" if include_aws else "sin_aws"
    other_variant = "sin_aws" if include_aws else "con_aws"

    audit_path = OUTPUT_DIR / f"targets_{family.lower()}.json"
    audit_data = {
        "familia": family,
        "variante": current_variant,
        "nivel": CURRENT_LEVEL,
        "semilla": seed,
        "target_ids_train": target_ids_train,
        "target_ids_test": target_ids_test,
    }

    with audit_path.open("w", encoding="utf-8") as file:
        json.dump(audit_data, file, ensure_ascii=False, indent=4)

    other_path = (
        BASE_OUTPUT_DIR / str(seed) / other_variant
        / LEVEL_DIRECTORIES[CURRENT_LEVEL]
        / audit_path.name
    )

    if not other_path.is_file():
        print(
            f"Auditoría: todavía no existe la referencia de {other_variant} "
            f"para el nivel {CURRENT_LEVEL}."
        )
        return audit_path

    with other_path.open("r", encoding="utf-8") as file:
        other_data = json.load(file)

    if other_data.get("familia") != family:
        raise ValueError("La familia no coincide en la auditoría.")
    if other_data.get("nivel") != CURRENT_LEVEL:
        raise ValueError("El nivel no coincide en la auditoría.")
    if other_data.get("semilla") != seed:
        raise ValueError("Las semillas no coinciden entre variantes.")

    train_match = set(target_ids_train) == set(other_data["target_ids_train"])
    test_match = set(target_ids_test) == set(other_data["target_ids_test"])

    if not train_match or not test_match:
        raise ValueError(
            "Los conjuntos de targets no coinciden entre las variantes "
            "con y sin AWS."
        )

    print("Auditoría de targets: entrenamiento y evaluación idénticos.")
    return audit_path


# ============================================================
# SALIDAS
# ============================================================

def save_predictions(
    family, metadata, y_true, y_pred, regions_true, regions_pred,
    countries_true, countries_pred, cities_true, cities_pred
):
    path = OUTPUT_DIR / f"predicciones_{family.lower()}.csv"
    errors = haversine_km(y_true, y_pred)
    fields = [
        "nodo_id", "ip",
        "region_real", "region_predicha",
        "pais_real", "pais_predicho",
        "ciudad_real", "ciudad_predicha",
        "latitude_real", "longitude_real",
        "latitude_predicha", "longitude_predicha", "error_km",
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i, item in enumerate(metadata):
            writer.writerow({
                "nodo_id": item.get("nodo_id", ""),
                "ip": item.get("ip", ""),
                "region_real": regions_true[i],
                "region_predicha": regions_pred[i],
                "pais_real": countries_true[i],
                "pais_predicho": countries_pred[i],
                "ciudad_real": cities_true[i],
                "ciudad_predicha": cities_pred[i],
                "latitude_real": f"{y_true[i, 0]:.8f}",
                "longitude_real": f"{y_true[i, 1]:.8f}",
                "latitude_predicha": f"{y_pred[i, 0]:.8f}",
                "longitude_predicha": f"{y_pred[i, 1]:.8f}",
                "error_km": f"{errors[i]:.6f}",
            })
    return path


def calculate_hierarchical_metrics(
    level, regions_true, regions_pred, countries_true, countries_pred,
    cities_true, cities_pred, y_true, y_pred
):
    metrics = calculate_coordinate_metrics(y_true, y_pred)
    metrics["accuracy_region"] = float(
        accuracy_score(regions_true, regions_pred)
    )

    if level >= 1:
        metrics["accuracy_pais"] = float(
            accuracy_score(countries_true, countries_pred)
        )
    if level >= 2:
        # Exactitud conjunta: país y ciudad deben ser correctos.
        real_location = np.asarray(
            [f"{c}|{city}" for c, city in zip(countries_true, cities_true)],
            dtype=object,
        )
        predicted_location = np.asarray(
            [f"{c}|{city}" for c, city in zip(countries_pred, cities_pred)],
            dtype=object,
        )
        metrics["accuracy_ciudad_pais"] = float(
            accuracy_score(real_location, predicted_location)
        )

    return metrics


def save_importance(family, regressors, landmark_ids):
    rows = []
    for region, regional in regressors.items():
        importances = regional["modelo"].feature_importances_
        order = np.argsort(importances)[::-1]
        for index in order:
            rows.append((region, landmark_ids[index], importances[index]))

    path = OUTPUT_DIR / f"importancia_landmarks_{family.lower()}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["region", "landmark_id", "importancia"])
        for region, landmark_id, importance in rows:
            writer.writerow([region, landmark_id, f"{importance:.10f}"])
    return path


# ============================================================
# EXPERIMENTO
# ============================================================

def train_and_evaluate(
    family, preparation_module, include_aws, level,
    country_to_region, aliases, expected_regions, city_mapping, seed=RANDOM_SEED
):
    print(f"\n{'=' * 62}")
    print(f"MODELO JERÁRQUICO: {family} | NIVEL {level}")
    print(f"{'=' * 62}")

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
    metadata_train = data["targets_train"]
    metadata_test = data["targets_test"]
    target_ids_train = list(data["target_ids_train"])
    target_ids_test = list(data["target_ids_test"])

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("X_train y X_test deben ser matrices bidimensionales.")
    if X_train.shape[1] != X_test.shape[1] or X_train.shape[1] != len(landmark_ids):
        raise ValueError("No coincide el número de landmarks.")
    if len(medians) != len(landmark_ids) or not np.all(np.isfinite(medians)):
        raise ValueError("Las medianas RTT no están alineadas con los landmarks.")
    if len(X_train) != len(y_train) or len(X_train) != len(metadata_train):
        raise ValueError("Los datos y metadatos de entrenamiento no están alineados.")
    if len(X_test) != len(y_test) or len(X_test) != len(metadata_test):
        raise ValueError("Los datos y metadatos de evaluación no están alineados.")
    if len(target_ids_train) != len(X_train) or len(target_ids_test) != len(X_test):
        raise ValueError("Los identificadores no están alineados con las muestras.")
    if len(set(target_ids_train)) != len(target_ids_train):
        raise ValueError("Hay targets duplicados en entrenamiento.")
    if len(set(target_ids_test)) != len(target_ids_test):
        raise ValueError("Hay targets duplicados en evaluación.")
    if set(target_ids_train) & set(target_ids_test):
        raise ValueError("Hay targets compartidos entre entrenamiento y evaluación.")

    for name, array in (
        ("X_train", X_train), ("X_test", X_test),
        ("y_train", y_train), ("y_test", y_test),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contiene valores no finitos.")

    audit_path = save_and_compare_target_ids(
        family, include_aws, target_ids_train, target_ids_test, seed
    )

    regions_train, countries_train, cities_train = build_labels(
        metadata_train, country_to_region, aliases,
        expected_regions, city_mapping
    )

    regions_test, countries_test, cities_test = build_labels(
        metadata_test, country_to_region, aliases,
        expected_regions, city_mapping
    )

    diagnostics_paths = save_training_diagnostics(
        family, include_aws, level,
        regions_train, countries_train, cities_train,
    )

    region_model, country_models, city_models = train_hierarchical_classifiers(
        X_train, regions_train, countries_train, cities_train, level, seed
    )

    regions_pred, countries_pred, cities_pred = predict_hierarchy(
        X_test, level, region_model, country_models, city_models
    )

    # La regresión se especializa por región real durante train y usa
    # la región predicha durante evaluación, evitando utilizar la etiqueta real.
    regional_regressors = train_regional_regressors(
        X_train, y_train, regions_train, seed
    )
    y_pred, fallback_count = predict_regional_coordinates(
        X_test, regions_pred, regional_regressors
    )

    metrics = calculate_hierarchical_metrics(
        level, regions_test, regions_pred, countries_test, countries_pred,
        cities_test, cities_pred, y_test, y_pred
    )
    metrics.update({
        "familia": family,
        "modelo": "RandomForest jerárquico",
        "nivel": level,
        "arquitectura": {
            0: "region",
            1: "region_pais",
            2: "region_pais_ciudad",
        }[level],
        "n_landmarks": int(X_train.shape[1]),
        "landmarks_ripe": int(data["landmarks_ripe"]),
        "landmarks_aws": int(data["landmarks_aws"]),
        "include_aws": bool(include_aws),
        "n_targets_entrenamiento": int(len(X_train)),
        "n_targets_evaluacion": int(len(X_test)),
        "semilla": seed,
        "regiones_entrenadas": sorted(regional_regressors.keys()),
        "muestras_por_regresor_regional": {
            region: item["n_muestras"]
            for region, item in regional_regressors.items()
        },
        "archivo_normalizacion_ciudades": str(CITY_NORMALIZATION_FILE),
        "ciudades_normalizadas": len(city_mapping),
        "predicciones_con_vector_respaldo": fallback_count,
        "diagnostico_distribucion": diagnostics_paths[0].name,
        "diagnostico_clasificadores": diagnostics_paths[1].name,
        "hiperparametros_clasificador": {**CLASSIFIER_PARAMETERS, "random_state": seed},
        "hiperparametros_regresor": {**REGRESSOR_PARAMETERS, "random_state": seed},
        "fecha_ejecucion_utc": datetime.now(timezone.utc).isoformat(),
    })

    model_path = OUTPUT_DIR / f"modelo_jerarquico_{family.lower()}.joblib"
    joblib.dump({
        "familia": family,
        "nivel": level,
        "region_model": region_model,
        "country_models": country_models if level >= 1 else {},
        "city_models": city_models if level >= 2 else {},
        "regional_regressors": regional_regressors,
        "landmark_ids": landmark_ids,
        "medianas_rtt": medians,
        "target_ids_train": target_ids_train,
        "target_ids_test": target_ids_test,
        "include_aws": bool(include_aws),
        "regiones": expected_regions,
        "country_to_region": country_to_region,
        "city_mapping": city_mapping,
        "preprocesamiento": {
            "metodo_imputacion": "mediana_por_landmark_calculada_solo_con_entrenamiento"
        },
        "hiperparametros_clasificador": {**CLASSIFIER_PARAMETERS, "random_state": seed},
        "hiperparametros_regresor": {**REGRESSOR_PARAMETERS, "random_state": seed},
        "semilla": seed,
    }, model_path)

    predictions_path = save_predictions(
        family, metadata_test, y_test, y_pred,
        regions_test, regions_pred, countries_test, countries_pred,
        cities_test, cities_pred,
    )

    metrics_path = OUTPUT_DIR / f"metricas_{family.lower()}.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    importance_path = save_importance(
        family, regional_regressors, landmark_ids
    )

    print(f"Landmarks: {len(landmark_ids)}")
    print(f"Targets entrenamiento: {len(X_train)}")
    print(f"Targets evaluación: {len(X_test)}")
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"Exactitud regional: {metrics['accuracy_region']:.4f}")
    if level >= 1:
        print(f"Exactitud país: {metrics['accuracy_pais']:.4f}")
    if level >= 2:
        print(
            "Exactitud conjunta país-ciudad: "
            f"{metrics['accuracy_ciudad_pais']:.4f}"
        )
    print(f"Error geográfico medio: {metrics['error_medio_km']:.2f} km")
    print(f"Error geográfico mediano: {metrics['error_mediano_km']:.2f} km")
    print(f"RMSE geográfico: {metrics['error_rmse_km']:.2f} km")

    print("\nFicheros:")
    print(f"  {model_path}")
    print(f"  {predictions_path}")
    print(f"  {metrics_path}")
    print(f"  {importance_path}")
    print(f"  {audit_path}")
    print(f"  {diagnostics_paths[0]}")
    print(f"  {diagnostics_paths[1]}")

    return metrics


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

CURRENT_LEVEL = 0


def main(argv=None):
    global OUTPUT_DIR, CURRENT_LEVEL

    parser = argparse.ArgumentParser(
        description="Entrena y evalúa el modelo jerárquico de geolocalización IP."
    )
    parser.add_argument(
        "--nivel",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="Nivel jerárquico: 0 región, 1 región-país, 2 región-país-ciudad.",
    )
    parser.add_argument(
        "--aws",
        action="store_true",
        help="Incluye los landmarks AWS además de los landmarks RIPE Atlas.",
    )
    parser.add_argument(
        "--semilla", type=int, default=RANDOM_SEED,
        help="Semilla aleatoria de la partición y el entrenamiento.",
    )
    args = parser.parse_args(argv)
    seed = args.semilla
    if not 0 <= seed <= 2**32 - 1:
        parser.error("La semilla debe estar entre 0 y 2**32 - 1.")

    CURRENT_LEVEL = args.nivel
    variant = "con_aws" if args.aws else "sin_aws"
    level_directory = LEVEL_DIRECTORIES[args.nivel]
    OUTPUT_DIR = BASE_OUTPUT_DIR / str(seed) / variant / level_directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in (
        "diagnostico_distribucion.csv",
        "diagnostico_clasificadores.csv",
    ):
        path = OUTPUT_DIR / filename

        if path.exists():
            path.unlink()

    print(f"Variante seleccionada: {variant}")
    print(f"Nivel jerárquico: {args.nivel} ({level_directory})")

    preparation_module = load_preparation_module()
    country_to_region, aliases, expected_regions = load_region_mapping()
    city_mapping = load_city_mapping()
    results = []

    for family in ("IPv4", "IPv6"):
        try:
            results.append(
                train_and_evaluate(
                    family,
                    preparation_module,
                    args.aws,
                    args.nivel,
                    country_to_region,
                    aliases,
                    expected_regions,
                    city_mapping,
                    seed,
                )
            )
        except Exception as error:
            print(f"\nERROR en {family}: {type(error).__name__}: {error}")

    if results:
        summary_path = OUTPUT_DIR / "resumen_metricas.csv"
        fields = [
            "familia", "modelo", "nivel",
            "n_landmarks", "n_targets_entrenamiento",
            "n_targets_evaluacion", "accuracy_region",
            "accuracy_pais", "accuracy_ciudad_pais",
            "error_medio_km", "error_mediano_km",
            "error_rmse_km", "error_p90_km", "error_maximo_km",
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
