#!/usr/bin/env python3
"""
Preparación común de datos para los modelos de geolocalización IP.

- Carga nodos.csv y las matrices RTT IPv4/IPv6.
- Selecciona landmarks RIPE Atlas y, opcionalmente, AWS.
- Construye vectores RTT por target RIPE Atlas.
- Divide los targets RIPE Atlas en entrenamiento y evaluación.
- Imputa RTT ausentes utilizando exclusivamente datos de entrenamiento.
- No utiliza nodos AWS como targets.
- No modifica los ficheros originales ni genera datasets intermedios.
"""

import csv
import math
import ipaddress
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURACIÓN
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

NODES_FILE = PROJECT_DIR / "Datos" / "procesados" / "nodos.csv"
PROCESSED_DIR = PROJECT_DIR / "Datos" / "procesados"
MATRICES_DIR = PROJECT_DIR / "Datos" / "matrices"

AWS_FILES = (
    "mediciones_AWS_DE.csv",
    "mediciones_AWS_ES.csv",
    "mediciones_AWS_NZ.csv",
    "mediciones_AWS_US.csv",
)

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

FAMILIES = {
    "IPv4": "matriz_rtt_ipv4.csv",
    "IPv6": "matriz_rtt_ipv6.csv",
}


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def normalize_family(value):
    """Normaliza la denominación de la familia IP."""
    value = (value or "").strip().lower()
    return {
        "ipv4": "IPv4",
        "ipv6": "IPv6",
    }.get(value)


def normalize_ip(value):
    """Normaliza una dirección IP para facilitar su comparación."""
    try:
        return str(ipaddress.ip_address(value.strip()))
    except (ValueError, AttributeError):
        return None


def parse_bool(value):
    """Convierte valores habituales de CSV a booleanos."""
    value = str(value).strip().lower()

    if value in ("true", "1", "yes", "si", "sí"):
        return True

    if value in ("false", "0", "no"):
        return False

    raise ValueError(f"Valor booleano no reconocido: {value!r}")


def parse_float(value):
    """Convierte un valor en número, admitiendo campos vacíos."""
    if value is None or str(value).strip() == "":
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


def is_aws(origin):
    """Identifica los nodos cuyo origen corresponde a AWS."""
    return "aws" in str(origin).strip().lower()


# ============================================================
# CARGA DE NODOS RIPE ATLAS
# ============================================================

def load_nodes(family):
    """
    Carga los nodos RIPE Atlas de una familia IP.

    Devuelve:
        landmarks_ripe: identificadores de landmarks RIPE Atlas.
        ripe_targets: targets RIPE Atlas con coordenadas conocidas.

    Los identificadores AWS se obtienen de los CSV de mediciones AWS,
    ya que deben coincidir con los nombres de las filas de la matriz RTT.
    """

    if not NODES_FILE.is_file():
        raise FileNotFoundError(f"No se encuentra el fichero: {NODES_FILE}")

    landmarks_ripe = {}
    ripe_targets = {}

    required_columns = {
        "nodo_id",
        "origen",
        "target",
        "familia",
        "ip",
        "latitude",
        "longitude",
        "city",
        "country",
        "region",
    }

    with NODES_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Faltan columnas en nodos.csv: {sorted(missing)}"
            )

        for row in reader:
            if normalize_family(row["familia"]) != family:
                continue

            node_id = (row["nodo_id"] or "").strip()
            origin = (row["origen"] or "").strip()
            ip = normalize_ip(row["ip"])

            if not node_id or not ip:
                continue

            target = parse_bool(row["target"])

            # Solo los nodos RIPE no target se cargan aquí como landmarks.
            if not target and not is_aws(origin):
                if node_id in landmarks_ripe:
                    raise ValueError(
                        f"Landmark RIPE duplicado: {node_id} ({family})"
                    )

                landmarks_ripe[node_id] = {"nodo_id": node_id}

            # Los targets utilizados para entrenar y evaluar son RIPE Atlas.
            elif target and not is_aws(origin):
                latitude = parse_float(row["latitude"])
                longitude = parse_float(row["longitude"])

                if latitude is None or longitude is None:
                    continue

                if not (-90 <= latitude <= 90):
                    raise ValueError(
                        f"Latitud inválida para {node_id}: {latitude}"
                    )

                if not (-180 <= longitude <= 180):
                    raise ValueError(
                        f"Longitud inválida para {node_id}: {longitude}"
                    )

                city = (row.get("city") or "").strip()
                country = (row.get("country") or "").strip()
                region = (row.get("region") or "").strip()

                metadata = {
                    "nodo_id": node_id,
                    "ip": ip,
                    "latitude": latitude,
                    "longitude": longitude,
                    "origen": origin,
                    "city": city,
                    "country": country,
                    "region": region,
                }

                if ip in ripe_targets:
                    raise ValueError(
                        f"Target RIPE duplicado: {ip} ({family})"
                    )

                ripe_targets[ip] = metadata

    return landmarks_ripe, ripe_targets


# ============================================================
# CARGA DE IDENTIFICADORES DE LANDMARKS AWS
# ============================================================

def load_aws_landmarks(family):
    """
    Obtiene los identificadores AWS desde los CSV de mediciones.

    Se utiliza la columna nodo_aws porque su valor debe coincidir
    exactamente con el identificador de origen de las filas de la matriz.
    """

    aws_landmarks = []

    for filename in AWS_FILES:
        file_path = PROCESSED_DIR / filename

        if not file_path.is_file():
            raise FileNotFoundError(
                f"No se encuentra el fichero de mediciones AWS: {file_path}"
            )

        with file_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            required_columns = {"nodo_aws", "familia"}
            missing = required_columns - set(reader.fieldnames or [])

            if missing:
                raise ValueError(
                    f"Faltan columnas en {filename}: {sorted(missing)}"
                )

            for row in reader:
                if normalize_family(row.get("familia")) != family:
                    continue

                node_id = (row.get("nodo_aws") or "").strip()

                if node_id and node_id not in aws_landmarks:
                    aws_landmarks.append(node_id)

    return aws_landmarks


# ============================================================
# CARGA DE MATRICES RTT
# ============================================================

def load_matrix(family):
    """
    Carga la matriz RTT de una familia.

    Devuelve:
        matrix: diccionario origen -> destino -> RTT.
        targets: direcciones IP presentes en las columnas.
    """

    matrix_file = MATRICES_DIR / FAMILIES[family]

    if not matrix_file.is_file():
        raise FileNotFoundError(
            f"No se encuentra la matriz: {matrix_file}"
        )

    matrix = {}

    with matrix_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader, None)

        if not header or header[0].strip().lower() != "origen":
            raise ValueError(
                f"Cabecera incorrecta en {matrix_file.name}"
            )

        targets = [normalize_ip(ip) for ip in header[1:]]

        if any(ip is None for ip in targets):
            raise ValueError(
                f"Hay direcciones IP no válidas en {matrix_file.name}"
            )

        if len(targets) != len(set(targets)):
            raise ValueError(
                f"Hay columnas de destino duplicadas en {matrix_file.name}"
            )

        for row in reader:
            if not row:
                continue

            source = row[0].strip()

            if not source:
                continue

            if source in matrix:
                raise ValueError(
                    f"Origen duplicado en la matriz: {source}"
                )

            if len(row) != len(targets) + 1:
                raise ValueError(
                    f"Fila con número incorrecto de columnas: {source}"
                )

            values = {}

            for ip, raw_value in zip(targets, row[1:]):
                rtt = parse_float(raw_value)
                if rtt is not None and rtt >= 0:
                    values[ip] = rtt

            matrix[source] = values

    return matrix, targets


# ============================================================
# CONSTRUCCIÓN DE VECTORES RTT
# ============================================================

def build_samples(targets, matrix, landmark_ids):
    """
    Construye la matriz de características X y las etiquetas Y.

    Cada fila de X representa un target.
    Cada columna de X representa un landmark.
    Cada fila de Y contiene latitud y longitud.
    """

    X = []
    Y = []
    metadata = []

    for target in targets:
        ip = target["ip"]

        vector = [
            matrix.get(landmark_id, {}).get(ip, np.nan)
            for landmark_id in landmark_ids
        ]

        X.append(vector)
        Y.append([target["latitude"], target["longitude"]])
        metadata.append(target)

    return (
        np.asarray(X, dtype=float).reshape(len(targets), len(landmark_ids)),
        np.asarray(Y, dtype=float).reshape(len(targets), 2),
        metadata,
    )


# ============================================================
# IMPUTACIÓN DE RTT AUSENTES
# ============================================================

def impute_missing_values(X_train, X_test):
    """
    Calcula una mediana por landmark utilizando solo entrenamiento.

    Elimina:
    - Landmarks sin ningún RTT disponible en entrenamiento.
    - Targets sin ningún RTT disponible en los landmarks conservados.

    Aplica las medianas calculadas a entrenamiento y evaluación.
    """

    # Identificar landmarks con al menos un RTT en entrenamiento.
    valid_features = np.any(np.isfinite(X_train), axis=0)

    if not np.any(valid_features):
        raise ValueError(
            "No existen landmarks con RTT disponibles en entrenamiento."
        )

    X_train = X_train[:, valid_features]
    X_test = X_test[:, valid_features]

    # Eliminar targets sin ninguna medición disponible.
    valid_train = np.any(np.isfinite(X_train), axis=1)
    valid_test = np.any(np.isfinite(X_test), axis=1)

    X_train = X_train[valid_train]
    X_test = X_test[valid_test]

    if len(X_train) == 0:
        raise ValueError(
            "No quedan targets válidos para entrenamiento."
        )

    if len(X_test) == 0:
        raise ValueError(
            "No quedan targets válidos para evaluación."
        )

    # Calcular medianas exclusivamente con entrenamiento.
    medians = np.nanmedian(X_train, axis=0)

    def fill_missing(X):
        X = X.copy()
        rows, columns = np.where(~np.isfinite(X))
        X[rows, columns] = medians[columns]
        return X

    X_train = fill_missing(X_train)
    X_test = fill_missing(X_test)

    return (
        X_train,
        X_test,
        valid_features,
        valid_train,
        valid_test,
        medians,
    )


# ============================================================
# PREPARACIÓN DEL EXPERIMENTO
# ============================================================

def preparar_experimento(
    family,
    landmark_ids=None,
    train_ratio=TRAIN_RATIO,
    seed=RANDOM_SEED,
    include_aws=False,
):
    """
    Prepara los datos de una familia IP.

    Parámetros:
        family:
            "IPv4" o "IPv6".

        landmark_ids:
            Lista opcional de identificadores de landmarks RIPE/AWS.
            Si no se indica, se utilizan todos los disponibles según
            include_aws.

        train_ratio:
            Proporción de targets RIPE Atlas para entrenamiento.

        seed:
            Semilla para reproducir la partición aleatoria.

        include_aws:
            Si es True, incorpora los landmarks AWS disponibles.
            Si es False, utiliza exclusivamente landmarks RIPE Atlas.

    Devuelve un diccionario con los conjuntos de entrenamiento y
    evaluación, los identificadores de landmarks y las medianas de
    imputación calculadas exclusivamente con entrenamiento.
    """

    if family not in FAMILIES:
        raise ValueError("La familia debe ser 'IPv4' o 'IPv6'.")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio debe estar entre 0 y 1.")

    if not isinstance(include_aws, bool):
        raise TypeError("include_aws debe ser un booleano.")

    # Cargar datos.
    ripe_landmarks, ripe_targets = load_nodes(family)
    aws_landmarks = (
        load_aws_landmarks(family) if include_aws else []
    )
    matrix, matrix_targets = load_matrix(family)

    # Comprobar qué landmarks aparecen como filas de la matriz.
    available_ripe = [
        node_id for node_id in ripe_landmarks
        if node_id in matrix
    ]

    available_aws = [
        node_id for node_id in aws_landmarks
        if node_id in matrix
    ]

    # Evitar identificadores ambiguos entre RIPE y AWS.
    overlap = set(available_ripe) & set(available_aws)
    if overlap:
        raise ValueError(
            "Hay identificadores presentes tanto en landmarks RIPE "
            f"como AWS: {sorted(overlap)}"
        )

    available_landmarks = available_ripe + available_aws

    if landmark_ids is None:
        selected_landmarks = available_landmarks.copy()
    else:
        selected_landmarks = list(landmark_ids)

        if len(selected_landmarks) != len(set(selected_landmarks)):
            raise ValueError("Hay landmarks duplicados en la selección.")

        unavailable = [
            node_id for node_id in selected_landmarks
            if node_id not in available_landmarks
        ]

        if unavailable:
            raise ValueError(
                f"Landmarks no disponibles en la matriz: {unavailable}"
            )

    if not selected_landmarks:
        raise ValueError("No hay landmarks disponibles.")

    # Contar los tipos de landmarks antes de filtrar por RTT.
    selected_ripe_count = sum(
        node_id in set(available_ripe) for node_id in selected_landmarks
    )
    selected_aws_count = sum(
        node_id in set(available_aws) for node_id in selected_landmarks
    )

    # Conservar targets RIPE que aparecen en las columnas de la matriz.
    ripe_list = [
        target
        for ip, target in ripe_targets.items()
        if ip in matrix_targets
    ]

    if len(ripe_list) < 2:
        raise ValueError(
            "Se necesitan al menos dos targets RIPE Atlas "
            "con coordenadas y presencia en la matriz."
        )

    # Orden determinista antes de la partición.
    ripe_list.sort(key=lambda item: item["ip"])

    # Partición aleatoria de targets RIPE Atlas.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(ripe_list))

    n_train = int(math.floor(len(ripe_list) * train_ratio))
    n_train = max(1, min(n_train, len(ripe_list) - 1))

    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    train_targets = [ripe_list[i] for i in train_indices]
    test_targets = [ripe_list[i] for i in test_indices]

    # Construcción de vectores RTT para los landmarks seleccionados.
    X_train_all, y_train_all, metadata_train_all = build_samples(
        train_targets, matrix, selected_landmarks
    )
    X_test_all, y_test_all, metadata_test_all = build_samples(
        test_targets, matrix, selected_landmarks
    )

    # La elegibilidad de los targets se determina exclusivamente con RIPE.
    # Así, AWS no puede añadir ni eliminar muestras de entrenamiento/evaluación.
    ripe_positions = [
        index for index, node_id in enumerate(selected_landmarks)
        if node_id in set(available_ripe)
    ]
    if not ripe_positions:
        raise ValueError(
            "Se necesita al menos un landmark RIPE para determinar "
            "los targets comunes entre los experimentos."
        )

    valid_ripe_features = np.any(
        np.isfinite(X_train_all[:, ripe_positions]), axis=0
    )
    retained_ripe_positions = [
        position
        for position, valid in zip(ripe_positions, valid_ripe_features)
        if valid
    ]
    if not retained_ripe_positions:
        raise ValueError(
            "No existen landmarks RIPE con RTT disponibles en entrenamiento."
        )

    # Un target es válido si tiene al menos un RTT RIPE en las columnas
    # RIPE que han demostrado disponibilidad durante el entrenamiento.
    valid_train = np.any(
        np.isfinite(X_train_all[:, retained_ripe_positions]), axis=1
    )
    valid_test = np.any(
        np.isfinite(X_test_all[:, retained_ripe_positions]), axis=1
    )
    if not np.any(valid_train):
        raise ValueError("No quedan targets válidos para entrenamiento.")
    if not np.any(valid_test):
        raise ValueError("No quedan targets válidos para evaluación.")

    X_train_common = X_train_all[valid_train]
    X_test_common = X_test_all[valid_test]
    y_train = y_train_all[valid_train]
    y_test = y_test_all[valid_test]
    metadata_train = [
        item for item, valid in zip(metadata_train_all, valid_train) if valid
    ]
    metadata_test = [
        item for item, valid in zip(metadata_test_all, valid_test) if valid
    ]

    # AWS puede añadir características, pero no modificar los targets.
    # Se conservan las columnas con al menos un RTT en entrenamiento.
    valid_features = np.any(np.isfinite(X_train_common), axis=0)
    if not np.any(valid_features):
        raise ValueError("No existen landmarks con RTT en entrenamiento.")

    X_train = X_train_common[:, valid_features]
    X_test = X_test_common[:, valid_features]
    medians = np.nanmedian(X_train, axis=0)

    def fill_missing(values):
        values = values.copy()
        rows, columns = np.where(~np.isfinite(values))
        values[rows, columns] = medians[columns]
        return values

    X_train = fill_missing(X_train)
    X_test = fill_missing(X_test)

    selected_landmarks = [
        node_id for node_id, valid in zip(selected_landmarks, valid_features)
        if valid
    ]

    final_ripe_count = sum(
        node_id in set(available_ripe) for node_id in selected_landmarks
    )
    final_aws_count = sum(
        node_id in set(available_aws) for node_id in selected_landmarks
    )

    target_ids_train = [item["nodo_id"] for item in metadata_train]
    target_ids_test = [item["nodo_id"] for item in metadata_test]

    return {
        "familia": family,
        "include_aws": include_aws,

        "landmark_ids": selected_landmarks,
        "landmarks_ripe": final_ripe_count,
        "landmarks_aws": final_aws_count,
        "landmarks_ripe_iniciales": selected_ripe_count,
        "landmarks_aws_iniciales": selected_aws_count,

        "X_train": X_train,
        "y_train": y_train,
        "targets_train": metadata_train,
        "target_ids_train": target_ids_train,

        "X_test": X_test,
        "y_test": y_test,
        "targets_test": metadata_test,
        "target_ids_test": target_ids_test,

        "medianas_rtt": medians,

        "semilla": seed,
        "proporcion_entrenamiento": train_ratio,
    }


# ============================================================
# EJECUCIÓN DE COMPROBACIÓN
# ============================================================

def mostrar_resumen(data):
    print(f"\n{'=' * 55}")
    print(f"PREPARACIÓN DEL EXPERIMENTO: {data['familia']}")
    print(f"{'=' * 55}")

    print(
        f"Landmarks RIPE Atlas: "
        f"{data['landmarks_ripe_iniciales']} disponibles, "
        f"{data['landmarks_ripe']} utilizados"
    )
    print(
        f"Landmarks AWS: "
        f"{data['landmarks_aws_iniciales']} disponibles, "
        f"{data['landmarks_aws']} utilizados"
    )
    print(f"Total de landmarks utilizados: {len(data['landmark_ids'])}")

    print(f"Targets de entrenamiento: {len(data['X_train']):,}")
    print(f"Targets de evaluación: {len(data['X_test']):,}")

    print(f"Dimensiones X_train: {data['X_train'].shape}")
    print(f"Dimensiones X_test:  {data['X_test'].shape}")

    print(f"Semilla aleatoria: {data['semilla']}")
    print(
        f"Proporción entrenamiento: "
        f"{data['proporcion_entrenamiento']:.0%}"
    )


def main():
    for family in FAMILIES:
        try:
            data = preparar_experimento(family)
            mostrar_resumen(data)
        except (ValueError, FileNotFoundError) as error:
            print(f"\nERROR en {family}: {error}")


if __name__ == "__main__":
    main()
