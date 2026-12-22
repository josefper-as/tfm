
#!/usr/bin/env python3
"""Genera matrices RTT históricas y temporales IPv4/IPv6."""

import csv
import math
import sqlite3
import statistics
from pathlib import Path
from datetime import datetime, timezone

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "../Datos/procesados").resolve()
DB_FILE = DATA_DIR / "mediciones.db"

AWS_FILES = [
    DATA_DIR / "mediciones_AWS_DE.csv",
    DATA_DIR / "mediciones_AWS_ES.csv",
    DATA_DIR / "mediciones_AWS_NZ.csv",
    DATA_DIR / "mediciones_AWS_US.csv",
]

OUT_DIR = (SCRIPT_DIR / "../Datos/matrices").resolve()

FAMILIES = ("IPv4", "IPv6")
TEMPORAL_YEARS = (2025, 2026)

AWS_TEMPORAL_DIR = DATA_DIR / "mediciones_AWS"
AWS_TEMPORAL_MONTHS = ("2026-12", "2027-01")
AWS_COUNTRIES = ("DE", "ES", "NZ", "US")


def parse_float(value):
    if value is None or str(value).strip() == "":
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) and number >= 0 else None


def normalize_family(value):
    value = (value or "").strip().lower()
    return {"ipv4": "IPv4", "ipv6": "IPv6"}.get(value)


class MedianAggregate:
    """Agregado SQLite que calcula la mediana de cada grupo."""

    def __init__(self):
        self.values = []

    def step(self, value):
        number = parse_float(value)
        if number is not None:
            self.values.append(number)

    def finalize(self):
        return (
            float(statistics.median(self.values))
            if self.values else None
        )


def read_csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encuentra el fichero de entrada: {path}"
        )

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def add_measurement(values, family, source, target, rtt):
    if family in FAMILIES and source and target and rtt is not None:
        values[family].setdefault((source, target), []).append(rtt)


def load_ripe(values):
    """
    Carga las matrices históricas completas de RIPE Atlas.
    Conserva el criterio de filtrado original.
    """

    if not DB_FILE.is_file():
        raise FileNotFoundError(
            f"No se encuentra la base de datos: {DB_FILE}"
        )

    query = """
        SELECT
            CASE
                WHEN LOWER(TRIM(family)) = 'ipv4' THEN 'IPv4'
                WHEN LOWER(TRIM(family)) = 'ipv6' THEN 'IPv6'
                WHEN CAST(af AS INTEGER) = 4 THEN 'IPv4'
                WHEN CAST(af AS INTEGER) = 6 THEN 'IPv6'
            END AS normalized_family,
            TRIM(source_node_id) AS source,
            TRIM(target_ip) AS target,
            MEDIAN(rtt_avg_ms) AS median_rtt
        FROM mediciones
        WHERE source_node_id IS NOT NULL
          AND TRIM(source_node_id) <> ''
          AND target_ip IS NOT NULL
          AND TRIM(target_ip) <> ''
          AND rtt_avg_ms IS NOT NULL
          AND LOWER(COALESCE(measurement_type, 'ping')) = 'ping'
          AND LOWER(COALESCE(measurement_source, '')) NOT LIKE '%aws%'
          AND (
                valid_rtt IS NULL
                OR LOWER(TRIM(CAST(valid_rtt AS TEXT)))
                   NOT IN ('false', '0', 'no')
          )
          AND (
                LOWER(TRIM(family)) IN ('ipv4', 'ipv6')
                OR CAST(af AS INTEGER) IN (4, 6)
          )
        GROUP BY normalized_family, source, target
        ORDER BY normalized_family, source, target
    """

    connection = sqlite3.connect(DB_FILE)
    connection.create_aggregate("MEDIAN", 1, MedianAggregate)

    counts = {family: 0 for family in FAMILIES}

    try:
        for family, source, target, median_rtt in connection.execute(query):
            if family in FAMILIES and median_rtt is not None:
                values[family].setdefault(
                    (source, target), []
                ).append(float(median_rtt))

                counts[family] += 1
    finally:
        connection.close()

    print(
        f"RIPE Atlas histórico: "
        f"{counts['IPv4']:,} parejas IPv4 y "
        f"{counts['IPv6']:,} parejas IPv6"
    )


def load_ripe_temporal(values, year):
    """
    Carga exclusivamente mediciones RIPE Atlas de un año concreto.

    Aplica los filtros de validez utilizados en el análisis
    de continuidad temporal.
    """

    if not DB_FILE.is_file():
        raise FileNotFoundError(
            f"No se encuentra la base de datos: {DB_FILE}"
        )

    query = """
        SELECT
            CASE
                WHEN LOWER(TRIM(family)) = 'ipv4' THEN 'IPv4'
                WHEN LOWER(TRIM(family)) = 'ipv6' THEN 'IPv6'
                WHEN CAST(af AS INTEGER) = 4 THEN 'IPv4'
                WHEN CAST(af AS INTEGER) = 6 THEN 'IPv6'
            END AS normalized_family,
            TRIM(source_node_id) AS source,
            TRIM(target_ip) AS target,
            MEDIAN(rtt_avg_ms) AS median_rtt
        FROM mediciones
        WHERE source_node_id IS NOT NULL
          AND TRIM(source_node_id) <> ''
          AND target_ip IS NOT NULL
          AND TRIM(target_ip) <> ''
          AND rtt_avg_ms IS NOT NULL
          AND timestamp_utc IS NOT NULL
          AND SUBSTR(timestamp_utc, 1, 4) = ?
          AND LOWER(COALESCE(measurement_type, 'ping')) = 'ping'
          AND LOWER(COALESCE(measurement_source, '')) NOT LIKE '%aws%'
          AND LOWER(TRIM(CAST(valid_rtt AS TEXT)))
              IN ('true', '1', 'yes')
          AND LOWER(TRIM(measurement_status))
              IN ('ongoing', 'stopped')
          AND (
                LOWER(TRIM(family)) IN ('ipv4', 'ipv6')
                OR CAST(af AS INTEGER) IN (4, 6)
          )
        GROUP BY normalized_family, source, target
        ORDER BY normalized_family, source, target
    """

    connection = sqlite3.connect(DB_FILE)
    connection.create_aggregate("MEDIAN", 1, MedianAggregate)

    counts = {family: 0 for family in FAMILIES}

    try:
        for family, source, target, median_rtt in connection.execute(
            query, (str(year),)
        ):
            if family in FAMILIES and median_rtt is not None:
                values[family].setdefault(
                    (source, target), []
                ).append(float(median_rtt))

                counts[family] += 1
    finally:
        connection.close()

    print(
        f"RIPE Atlas {year}: "
        f"{counts['IPv4']:,} parejas IPv4 y "
        f"{counts['IPv6']:,} parejas IPv6"
    )


def load_aws(values):
    """Carga las mediciones AWS para las matrices históricas."""

    rows_read = 0
    valid_rows = 0

    for path in AWS_FILES:
        for row in read_csv_rows(path):
            rows_read += 1

            family = normalize_family(row.get("familia"))
            source = (row.get("nodo_aws") or "").strip()
            target = (row.get("target_ip") or "").strip()
            rtt = parse_float(row.get("rtt_avg_ms"))

            if family in FAMILIES and source and target and rtt is not None:
                add_measurement(values, family, source, target, rtt)
                valid_rows += 1

    print(
        f"AWS: {rows_read:,} filas leídas de CSV; "
        f"{valid_rows:,} registros con RTT válido"
    )


def load_aws_temporal(values, month):
    """Carga las mediciones AWS correspondientes a un mes UTC."""

    if not AWS_TEMPORAL_DIR.is_dir():
        raise FileNotFoundError(
            f"No se encuentra el directorio: {AWS_TEMPORAL_DIR}"
        )

    rows_read = 0
    valid_rows = 0
    invalid_timestamps = 0
    files_read = 0
    sources_found = set()

    for country in AWS_COUNTRIES:
        source = f"AWS_{country}"

        paths = sorted(
            AWS_TEMPORAL_DIR.glob(
                f"????-??-??_mediciones_AWS_{country}.csv"
            )
        )

        for path in paths:
            files_read += 1

            for row in read_csv_rows(path):
                try:
                    timestamp = datetime.fromisoformat(
                        row["timestamp_utc"].replace("Z", "+00:00")
                    )

                    if timestamp.tzinfo is None:
                        raise ValueError("Timestamp sin zona horaria")

                    timestamp = timestamp.astimezone(timezone.utc)

                except (KeyError, ValueError, TypeError):
                    invalid_timestamps += 1
                    continue

                if timestamp.strftime("%Y-%m") != month:
                    continue

                rows_read += 1

                family = normalize_family(row.get("familia"))
                target = (row.get("target_ip") or "").strip()
                rtt = parse_float(row.get("rtt_avg_ms"))
                status = (row.get("estado") or "").strip().lower()

                if (
                    family in FAMILIES
                    and target
                    and rtt is not None
                    and status == "respuesta"
                ):
                    add_measurement(
                        values, family, source, target, rtt
                    )

                    valid_rows += 1
                    sources_found.add(source)

    print(
        f"AWS {month}: "
        f"{files_read:,} ficheros consultados; "
        f"{rows_read:,} filas del periodo; "
        f"{valid_rows:,} registros con RTT válido"
    )

    if invalid_timestamps:
        print(
            f"WARNING: {invalid_timestamps:,} registros "
            "con timestamp inválido."
        )

    missing_sources = {
        f"AWS_{country}" for country in AWS_COUNTRIES
    } - sources_found

    if missing_sources:
        print(
            f"WARNING: AWS {month}: landmarks sin RTT válido: "
            f"{', '.join(sorted(missing_sources))}"
        )


def write_matrix(family, values, suffix=""):
    """Construye y guarda la matriz RTT de una familia."""

    pairs = {
        (source, target): statistics.median(rtts)
        for (source, target), rtts in values[family].items()
        if rtts
    }

    sources = sorted({source for source, _ in pairs})
    targets = sorted({target for _, target in pairs})

    output = (
        OUT_DIR / f"matriz_rtt_{family.lower()}{suffix}.csv"
    )

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["origen", *targets])

        for source in sources:
            writer.writerow([
                source,
                *(
                    pairs.get((source, target), "")
                    for target in targets
                ),
            ])

    print(
        f"{output.name}: "
        f"{len(sources):,} orígenes, "
        f"{len(targets):,} destinos, "
        f"{len(pairs):,} parejas con RTT válido"
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Matrices históricas: RIPE Atlas + AWS.
    historical_values = {
        family: {} for family in FAMILIES
    }

    load_ripe(historical_values)
    load_aws(historical_values)

    for family in FAMILIES:
        write_matrix(family, historical_values)

    # 2. Matrices temporales: exclusivamente RIPE Atlas.
    for year in TEMPORAL_YEARS:
        temporal_values = {
            family: {} for family in FAMILIES
        }

        load_ripe_temporal(temporal_values, year)

        for family in FAMILIES:
            write_matrix(
                family,
                temporal_values,
                suffix=f"_{year}"
            )

    # 3. Matrices temporales: exclusivamente AWS.
    for month in AWS_TEMPORAL_MONTHS:
        aws_temporal_values = {
            family: {} for family in FAMILIES
        }

        load_aws_temporal(aws_temporal_values, month)

        for family in FAMILIES:
            if not aws_temporal_values[family]:
                print(
                    f"WARNING: No hay mediciones válidas "
                    f"AWS {family} para {month}. "
                    "No se generará la matriz."
                )
                continue

            write_matrix(
                family,
                aws_temporal_values,
                suffix=f"_AWS_{month}"
            )

    print("\nConstrucción de matrices finalizada.")


if __name__ == "__main__":
    main()
