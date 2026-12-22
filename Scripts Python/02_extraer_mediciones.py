#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recupera mediciones ICMP existentes de RIPE Atlas.

Entrada: ../Datos/procesados/nodos.csv
Salida: ../Datos/procesados/mediciones.db (SQLite)
No crea mediciones nuevas. Cada lote se guarda inmediatamente y puede
reanudarse mediante un checkpoint. Limita a cinco las ejecuciones totales por pareja landmark-target.
Las ejecuciones ya almacenadas cuentan igual que las recuperadas ahora.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import requests
from dotenv import load_dotenv

BASE_URL = "https://atlas.ripe.net/api/v2"
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "../Datos/procesados").resolve()
NODES_FILE = DATA_DIR / "nodos.csv"
OUTPUT_FILE = DATA_DIR / "mediciones.db"
DB_TABLE = "mediciones"
CHECKPOINT_FILE = DATA_DIR / "mediciones_checkpoint.json"
PAGE_SIZE = 500
PROBE_BATCH_SIZE = 15
MAX_MEDICIONES = 5
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 45
MAX_RESPONSE_SECONDS = 150
MAX_RETRIES = 4

CSV_FIELDS = [
    "measurement_id", "measurement_source", "measurement_type", "protocol",
    "measurement_status", "measurement_start", "measurement_stop",
    "family", "af", "probe_id", "source_node_id", "source_anchor_id",
    "source_ip", "source_asn", "source_latitude", "source_longitude",
    "source_city", "source_country", "source_region",
    "target_node_id", "target_ip", "target_asn", "target_latitude",
    "target_longitude", "target_city", "target_country", "target_region",
    "timestamp", "timestamp_utc", "rtt_avg_ms", "rtt_min_ms", "rtt_max_ms",
    "rtt_samples_ms", "packets_sent", "packets_received", "packet_loss_pct",
    "valid_rtt", "execution_index", "description"
]


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_api_key() -> str:
    # Buscar .env en el directorio de ejecución y en los directorios superiores
    # habituales (el script suele estar dentro de una carpeta de scripts).
    candidates = [Path.cwd() / ".env", SCRIPT_DIR / ".env"]
    candidates.extend(parent / ".env" for parent in list(SCRIPT_DIR.parents)[:4])
    for path in candidates:
        if path.is_file():
            load_dotenv(path, override=False)

    names = (
        "RIPE_ATLAS_API_KEY", "RIPE_ATLAS_KEY", "ATLAS_API_KEY",
        "RIPE_ATLAS_API", "RIPE_KEY"
    )
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    raise RuntimeError(
        "No se ha encontrado la clave API en .env. Usa una variable como "
        "RIPE_ATLAS_API_KEY=... (o RIPE_ATLAS_KEY / ATLAS_API_KEY)."
    )


def truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "si", "sí"}


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def as_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def as_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def family_to_af(family: str) -> int:
    if family == "IPv4":
        return 4
    if family == "IPv6":
        return 6
    raise ValueError(f"Familia IP no reconocida: {family!r}")


def read_nodes() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Carga landmarks y exclusivamente targets RIPE Atlas."""
    if not NODES_FILE.is_file():
        raise FileNotFoundError(f"No existe el fichero de nodos: {NODES_FILE}")
    with NODES_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"nodo_id", "origen", "target", "familia", "ip", "probe_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en nodos.csv: {', '.join(sorted(missing))}")
        raw_nodes = list(reader)
    landmarks, targets = [], []
    ignored = 0
    for raw in raw_nodes:
        row = {key: clean(value) for key, value in raw.items()}
        row["_af"] = family_to_af(row["familia"])
        row["_probe_id"] = as_int(row.get("probe_id"))
        row["_latitude"] = as_float(row.get("latitude"))
        row["_longitude"] = as_float(row.get("longitude"))
        row["_target"] = truthy(row.get("target"))
        source = row.get("origen", "").upper().replace("-", "_").replace(" ", "_")
        if not row["_target"]:
            if row["_probe_id"] is not None and row.get("ip"):
                landmarks.append(row)
        elif source in {"RIPE_ATLAS", "RIPEATLAS"} and row.get("ip"):
            targets.append(row)
        else:
            ignored += 1
    if not landmarks:
        raise ValueError("No se han encontrado landmarks (target=false y probe_id válido).")
    if not targets:
        raise ValueError("No se han encontrado targets RIPE Atlas (target=true y origen=RIPE_ATLAS).")
    seen = {}
    for node in landmarks:
        key = (node["_af"], node["_probe_id"])
        previous = seen.get(key)
        if previous and previous != node["nodo_id"]:
            logging.warning("El probe %s aparece en varios landmarks de %s (%s y %s).", key[1], node["familia"], previous, node["nodo_id"])
        else:
            seen[key] = node["nodo_id"]
    logging.info("Nodos cargados: %d landmarks, %d targets RIPE Atlas; %d targets ajenos ignorados.", len(landmarks), len(targets), ignored)
    return landmarks, targets


def measurement_probe_ids(measurement: dict[str, Any]) -> set[int] | None:
    """Devuelve los probes asociados a una medición; None si el campo no viene."""
    raw = measurement.get("probes")
    if raw is None:
        return None

    ids: set[int] = set()
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                value = item.get("id", item.get("probe_id", item.get("prb_id")))
            else:
                value = item
            probe_id = as_int(value)
            if probe_id is not None:
                ids.add(probe_id)
    elif isinstance(raw, str):
        for value in raw.split(","):
            probe_id = as_int(value)
            if probe_id is not None:
                ids.add(probe_id)
    return ids


def make_time_window(days: int) -> tuple[str, str]:
    """Ventana UTC inferior a 365 días, en el formato ISO aceptado por la API."""
    stop = datetime.now(timezone.utc).replace(microsecond=0)
    start = stop - timedelta(days=days)
    return (
        start.strftime("%Y-%m-%dT%H:%M:%S"),
        stop.strftime("%Y-%m-%dT%H:%M:%S"),
    )


class AtlasClient:
    def __init__(self, api_key: str):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Key {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "TFM-IP-Geolocation/1.0",
        })


    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """Descarga el cuerpo con límite temporal por intento y reintentos."""
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            response = None
            started = time.monotonic()
            try:
                logging.info("Petición RIPE Atlas (%s), intento %d/%d.", method, attempt, MAX_RETRIES)
                response = self.session.request(method, url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), stream=True, **kwargs)
                if response.status_code == 429 or response.status_code >= 500:
                    retry = response.headers.get("Retry-After", "")
                    delay = int(retry) if retry.isdigit() else min(2 ** (attempt - 1), 30)
                    response.close()
                    if attempt < MAX_RETRIES:
                        logging.warning("RIPE Atlas HTTP %s; reintento en %ss.", response.status_code, delay)
                        time.sleep(delay)
                        continue
                response.raise_for_status()
                chunks, total = [], 0
                for chunk in response.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    chunks.append(chunk)
                    if time.monotonic() - started > MAX_RESPONSE_SECONDS:
                        raise requests.exceptions.Timeout(f"Descarga superior a {MAX_RESPONSE_SECONDS}s")
                response._content = b"".join(chunks)
                response._content_consumed = True
                logging.info("Respuesta recibida: HTTP %s, %.2f MB en %.1f s.", response.status_code, total / 1048576, time.monotonic() - started)
                return response
            except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.ContentDecodingError) as exc:
                last_error = exc
                if response is not None:
                    response.close()
                if attempt < MAX_RETRIES:
                    delay = min(2 ** (attempt - 1), 30)
                    logging.warning("Fallo de descarga (%s); reintento %d/%d en %ss.", exc, attempt, MAX_RETRIES, delay)
                    time.sleep(delay)
                else:
                    logging.error("Petición agotó los %d intentos: %s", MAX_RETRIES, exc)
        raise RuntimeError(f"No se pudo completar la petición tras {MAX_RETRIES} intentos: {last_error}") from last_error

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """Obtiene JSON y reintenta también si el cuerpo llega truncado o inválido."""
        for attempt in range(3):
            response = self.request("GET", url, params=params)
            try:
                parse_started = time.monotonic()
                payload = response.json()
                logging.info("JSON interpretado en %.1f s.", time.monotonic() - parse_started)
                response.close()
                return payload
            except requests.exceptions.JSONDecodeError as exc:
                response.close()
                if attempt == 2:
                    raise RuntimeError(
                        f"RIPE Atlas devolvió JSON incompleto tras 3 intentos: {url}"
                    ) from exc
                delay = min(2 ** attempt, 10)
                logging.warning(
                    "Respuesta JSON incompleta; reintento %d/3 en %ss.",
                    attempt + 1, delay,
                )
                time.sleep(delay)
        raise RuntimeError(f"No se pudo interpretar la respuesta JSON de RIPE Atlas: {url}")

    def paginated(self, url: str, params: dict[str, Any]) -> Iterable[dict[str, Any]]:
        next_url: str | None = url
        first = True
        while next_url:
            payload = self.get_json(next_url, params=params if first else None)
            first = False
            if isinstance(payload, list):
                for item in payload:
                    yield item
                break
            for item in payload.get("results", []):
                yield item
            next_url = payload.get("next")

    def find_measurements(self, target_ip: str, af: int) -> list[dict[str, Any]]:
        params = {
            "target": target_ip,
            "type": "ping",
            "af": af,
            "optional_fields": "probes",
            "page_size": PAGE_SIZE,
            "format": "json",
        }
        return list(self.paginated(f"{BASE_URL}/measurements/", params))

    def get_results(
        self,
        measurement_id: int,
        probe_ids: list[int],
        start: str,
        stop: str,
    ) -> list[dict[str, Any]]:
        """Descarga resultados para un lote de probes (máximo PROBE_BATCH_SIZE)."""
        batch = sorted(set(probe_ids))
        if len(batch) > PROBE_BATCH_SIZE:
            raise ValueError(
                f"get_results admite como máximo {PROBE_BATCH_SIZE} probes por petición."
            )
        if not batch:
            return []
        params = {
            "probe_ids": ",".join(map(str, batch)),
            "start": start,
            "stop": stop,
            "format": "json",
        }
        payload = self.get_json(
            f"{BASE_URL}/measurements/{measurement_id}/results/",
            params=params,
        )
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            return payload["results"]
        results: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            item.setdefault("prb_id", as_int(key))
                            results.append(item)
        return results



def result_rtts(result: dict[str, Any]) -> list[float]:
    values: list[float] = []
    for packet in result.get("result", []) or []:
        if isinstance(packet, dict):
            value = as_float(packet.get("rtt"))
            if value is not None:
                values.append(value)
    return values


def timestamp_iso(timestamp: Any) -> str:
    value = as_float(timestamp)
    if value is None:
        return ""
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def measurement_status_name(measurement: dict[str, Any]) -> str:
    status = measurement.get("status", "")
    if isinstance(status, dict):
        return clean(status.get("name") or status.get("id"))
    return clean(status)


def make_output_row(
    measurement: dict[str, Any], result: dict[str, Any], source: dict[str, Any],
    target: dict[str, Any], measurement_source: str, execution_index: str = ""
) -> dict[str, Any]:
    rtts = result_rtts(result)
    avg = as_float(result.get("avg"))
    minimum = as_float(result.get("min"))
    maximum = as_float(result.get("max"))
    if avg is None and rtts:
        avg = sum(rtts) / len(rtts)
    if minimum is None and rtts:
        minimum = min(rtts)
    if maximum is None and rtts:
        maximum = max(rtts)

    sent = as_int(result.get("sent"))
    received = as_int(result.get("rcvd"))
    if received is None:
        received = len(rtts)
    loss = None
    if sent and sent > 0 and received is not None:
        loss = round(max(0.0, (sent - received) / sent * 100.0), 4)

    ts = result.get("timestamp")
    af = as_int(result.get("af")) or target["_af"]
    protocol = clean(measurement.get("protocol")) or "ICMP"
    row = {
        "measurement_id": clean(result.get("msm_id") or measurement.get("id")),
        "measurement_source": measurement_source,
        "measurement_type": clean(measurement.get("type")) or "ping",
        "protocol": protocol,
        "measurement_status": measurement_status_name(measurement),
        "measurement_start": clean(measurement.get("start_time")),
        "measurement_stop": clean(measurement.get("stop_time")),
        "family": "IPv4" if af == 4 else "IPv6",
        "af": af,
        "probe_id": clean(result.get("prb_id") or result.get("probe_id") or source.get("_probe_id")),
        "source_node_id": source.get("nodo_id", ""),
        "source_anchor_id": source.get("anchor_id", ""),
        "source_ip": source.get("ip", ""),
        "source_asn": source.get("asn", ""),
        "source_latitude": source.get("latitude", ""),
        "source_longitude": source.get("longitude", ""),
        "source_city": source.get("city", ""),
        "source_country": source.get("country", ""),
        "source_region": source.get("region", ""),
        "target_node_id": target.get("nodo_id", ""),
        "target_ip": clean(result.get("dst_addr")) or target.get("ip", ""),
        "target_asn": target.get("asn", ""),
        "target_latitude": target.get("latitude", ""),
        "target_longitude": target.get("longitude", ""),
        "target_city": target.get("city", ""),
        "target_country": target.get("country", ""),
        "target_region": target.get("region", ""),
        "timestamp": clean(ts),
        "timestamp_utc": timestamp_iso(ts),
        "rtt_avg_ms": avg if avg is not None else "",
        "rtt_min_ms": minimum if minimum is not None else "",
        "rtt_max_ms": maximum if maximum is not None else "",
        "rtt_samples_ms": json.dumps(rtts, separators=(",", ":")),
        "packets_sent": sent if sent is not None else "",
        "packets_received": received if received is not None else "",
        "packet_loss_pct": loss if loss is not None else "",
        "valid_rtt": bool(rtts or avg is not None),
        "execution_index": execution_index,
        "description": clean(measurement.get("description")),
    }
    return row


def timestamp_sort_value(value: Any) -> float:
    """Convierte timestamps Unix o ISO a un valor ordenable."""
    number = as_float(value)
    if number is not None:
        return number
    text = clean(value)
    if not text:
        return float("-inf")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except ValueError:
        return float("-inf")


def pair_key(row: dict[str, Any]) -> tuple[int, str, str]:
    """Identifica una pareja landmark-target sin mezclar familias IP."""
    return (
        as_int(row.get("af")) or 0,
        clean(row.get("source_node_id")),
        clean(row.get("target_node_id")),
    )


def is_periodic_or_unknown(measurement: dict[str, Any]) -> bool:
    """Solo considera segura la parada anticipada si interval=0 explícitamente."""
    interval = as_int(measurement.get("interval"))
    return interval is None or interval > 0


def quote_identifier(name: str) -> str:
    """Escapa identificadores SQL (nombres de tabla/columna)."""
    return '"' + name.replace('"', '""') + '"'


def open_database() -> sqlite3.Connection:
    """Abre y valida la base de datos SQLite existente."""
    if not OUTPUT_FILE.is_file():
        legacy_path = SCRIPT_DIR / "mediciones.db"
        if legacy_path.is_file() and legacy_path.resolve() != OUTPUT_FILE.resolve():
            raise FileNotFoundError(
                f"No se encuentra la base de datos en {OUTPUT_FILE}.\n"
                f"Se ha encontrado una posible copia en {legacy_path}.\n"
                "Mueve mediciones.db a Datos/procesados/ o ajusta OUTPUT_FILE."
            )
        raise FileNotFoundError(
            f"No existe la base de datos SQLite: {OUTPUT_FILE}. "
            "Convierte primero mediciones.csv a mediciones.db."
        )

    connection = sqlite3.connect(OUTPUT_FILE, timeout=60)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=60000")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")

    table_exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (DB_TABLE,),
    ).fetchone()
    if not table_exists:
        connection.close()
        raise RuntimeError(
            f"La base de datos {OUTPUT_FILE} no contiene la tabla '{DB_TABLE}'. "
            "Comprueba que estás utilizando la base de datos convertida."
        )

    columns = {
        row[1] for row in connection.execute(
            f"PRAGMA table_info({quote_identifier(DB_TABLE)})"
        )
    }
    missing = set(CSV_FIELDS) - columns
    if missing:
        connection.close()
        raise RuntimeError(
            "La tabla mediciones no contiene todas las columnas esperadas: "
            + ", ".join(sorted(missing))
        )

    # Índice para comprobar duplicados sin recorrer los 4,2 millones de filas.
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS idx_mediciones_dedup "
        f"ON {quote_identifier(DB_TABLE)} "
        "(measurement_id, probe_id, timestamp, target_ip, target_node_id, execution_index)"
    )
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS idx_mediciones_pareja "
        f"ON {quote_identifier(DB_TABLE)} (af, source_node_id, target_node_id)"
    )

    connection.commit()
    return connection


def load_pair_counts(connection: sqlite3.Connection) -> dict[tuple[int, str, str], int]:
    """Cuenta ejecuciones de toda la base de datos, sin distinguir su antigüedad.

    Una ejecución se identifica por la combinación measurement_id + timestamp
    para cada pareja (af, source_node_id, target_node_id). Así, los paquetes
    ICMP de una misma ejecución no se cuentan como ejecuciones independientes.
    """
    counts: dict[tuple[int, str, str], int] = defaultdict(int)
    query = f"""
        SELECT af, source_node_id, target_node_id, COUNT(*)
        FROM (
            SELECT DISTINCT
                CAST(af AS INTEGER) AS af,
                source_node_id,
                target_node_id,
                measurement_id,
                timestamp
            FROM {quote_identifier(DB_TABLE)}
            WHERE LOWER(measurement_type) = 'ping'
        )
        GROUP BY af, source_node_id, target_node_id
    """
    for af, source_id, target_id, amount in connection.execute(query):
        counts[(as_int(af) or 0, clean(source_id), clean(target_id))] = int(amount)
    return counts


def row_exists(connection: sqlite3.Connection, row: dict[str, Any]) -> bool:
    """Comprueba si la fila ya existe en la tabla principal."""
    query = (
        f"SELECT 1 FROM {quote_identifier(DB_TABLE)} WHERE "
        "measurement_id=? AND probe_id=? AND timestamp=? AND target_ip=? "
        "AND target_node_id=? AND execution_index=? LIMIT 1"
    )
    values = tuple(clean(row.get(field)) for field in (
        "measurement_id", "probe_id", "timestamp", "target_ip",
        "target_node_id", "execution_index",
    ))
    return connection.execute(query, values).fetchone() is not None


def append_db_rows(
    connection: sqlite3.Connection,
    new_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inserta filas nuevas en la tabla común, sin tabla de control separada."""
    if not new_rows:
        return []

    columns_sql = ", ".join(quote_identifier(field) for field in CSV_FIELDS)
    placeholders = ", ".join("?" for _ in CSV_FIELDS)
    insert_sql = (
        f"INSERT INTO {quote_identifier(DB_TABLE)} ({columns_sql}) "
        f"VALUES ({placeholders})"
    )
    inserted: list[dict[str, Any]] = []
    try:
        with connection:
            for row in new_rows:
                if row_exists(connection, row):
                    continue
                values = tuple(
                    clean(row.get(field)) if row.get(field) is not None else ""
                    for field in CSV_FIELDS
                )
                connection.execute(insert_sql, values)
                inserted.append(row)
    except sqlite3.Error:
        logging.exception("Error insertando resultados en SQLite; se revierte el lote.")
        raise

    if inserted:
        logging.info("Guardadas %d filas nuevas en %s.", len(inserted), OUTPUT_FILE.name)
    return inserted


def collect_existing(
    client: AtlasClient,
    connection: sqlite3.Connection,
    landmarks: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    start: str,
    stop: str,
    max_mediciones: int = MAX_MEDICIONES,
) -> int:
    """Descarga primero los lotes normales y reintenta los fallidos al final."""
    total_inserted = 0
    counts = load_pair_counts(connection)
    completed = load_checkpoints()
    failed_at_start = set(load_checkpoint_document().get("failed", []))
    deferred_batches: list[tuple[str, int, list[dict[str, Any]], dict[str, Any], list[int], str]] = []

    source_by_af_probe: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    probe_ids_by_af: dict[int, set[int]] = defaultdict(set)
    for node in landmarks:
        source_by_af_probe[(node["_af"], node["_probe_id"])].append(node)
        probe_ids_by_af[node["_af"]].add(node["_probe_id"])

    targets_by_af_ip: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        targets_by_af_ip[(target["_af"], target["ip"])].append(target)

    def pair_saturated(af: int, source: dict[str, Any], target: dict[str, Any]) -> bool:
        return counts[(af, source["nodo_id"], target["nodo_id"])] >= max_mediciones

    def process_batch(
        target_ip: str,
        af: int,
        target_nodes: list[dict[str, Any]],
        measurement: dict[str, Any],
        batch: list[int],
        key: str,
        *,
        retry: bool = False,
    ) -> None:
        nonlocal total_inserted
        msm_id = as_int(measurement.get("id"))
        if msm_id is None:
            return

        # Si las parejas del lote ya alcanzaron el límite, no hace falta volver
        # a consultar la API: se cierra el checkpoint como trabajo innecesario.
        relevant_pairs = [
            (source, target)
            for probe_id in batch
            for source in source_by_af_probe.get((af, probe_id), [])
            for target in target_nodes
        ]
        if relevant_pairs and all(pair_saturated(af, source, target) for source, target in relevant_pairs):
            clear_failed_checkpoint(key)
            completed.add(key)
            save_checkpoints(completed)
            logging.info("Lote %s: omitido porque todas sus parejas ya alcanzaron el límite.", msm_id)
            return

        logging.info(
            "%s medición %s (%s): %d probes.",
            "Reintentando" if retry else "Descargando",
            msm_id, "fase final" if retry else "recopilación principal", len(batch),
        )
        try:
            results = client.get_results(msm_id, batch, start, stop)
        except (requests.RequestException, RuntimeError) as exc:
            record_failed_checkpoint(key)
            if not retry:
                # También se reintentan al final los lotes que fallen durante
                # esta misma ejecución, no solo los que venían del checkpoint.
                deferred_batches.append((target_ip, af, target_nodes, measurement, batch, key))
            logging.error(
                "%s medición %s (%s), probes %s. Se mantiene pendiente: %s",
                "Falló el reintento de" if retry else "No se pudieron recuperar resultados de",
                msm_id, target_ip, ",".join(map(str, batch)), exc,
            )
            return

        results.sort(
            key=lambda result: timestamp_sort_value(result.get("timestamp")),
            reverse=True,
        )
        batch_rows: list[dict[str, Any]] = []
        pending_keys: set[tuple[str, ...]] = set()
        pending_counts: dict[tuple[int, str, str], int] = defaultdict(int)

        for result in results:
            result_probe = as_int(result.get("prb_id") or result.get("probe_id"))
            result_af = as_int(result.get("af")) or af
            result_dst = clean(result.get("dst_addr"))
            if result_probe is None or result_probe not in batch or result_af != af:
                continue
            if result_dst and result_dst != target_ip:
                continue

            for source in source_by_af_probe.get((af, result_probe), []):
                for target in target_nodes:
                    pair = (af, source["nodo_id"], target["nodo_id"])
                    if counts[pair] + pending_counts[pair] >= max_mediciones:
                        continue
                    out = make_output_row(measurement, result, source, target, "existente")
                    out_key = row_key(out)
                    if out_key in pending_keys or row_exists(connection, out):
                        continue
                    batch_rows.append(out)
                    pending_keys.add(out_key)
                    pending_counts[pair] += 1

        inserted_rows = append_db_rows(connection, batch_rows)
        for row in inserted_rows:
            counts[pair_key(row)] += 1
        total_inserted += len(inserted_rows)

        clear_failed_checkpoint(key)
        completed.add(key)
        save_checkpoints(completed)
        logging.info(
            "Medición %s: lote completado; %d resultados nuevos guardados.",
            msm_id, len(inserted_rows),
        )

    total_targets = len(targets_by_af_ip)
    for index, ((af, target_ip), target_nodes) in enumerate(targets_by_af_ip.items(), 1):
        candidate_probe_ids = probe_ids_by_af.get(af, set())
        if not candidate_probe_ids:
            continue

        target_label = ", ".join(sorted({node["nodo_id"] for node in target_nodes}))
        logging.info(
            "Buscando mediciones existentes %d/%d: %s (IPv%s).",
            index, total_targets, target_label, af,
        )

        pairs = [
            (source, target)
            for probe_id in candidate_probe_ids
            for source in source_by_af_probe.get((af, probe_id), [])
            for target in target_nodes
        ]
        if pairs and all(pair_saturated(af, source, target) for source, target in pairs):
            logging.info("%s: todas las parejas ya tienen %d ejecuciones en total.", target_ip, max_mediciones)
            continue

        measurements = client.find_measurements(target_ip, af)
        measurements = [
            measurement for measurement in measurements
            if clean(measurement.get("type")).lower() == "ping"
            and (as_int(measurement.get("af")) in (None, af))
            and clean(measurement.get("protocol")).upper() in {"", "ICMP", "PING"}
            and as_int(measurement.get("id")) is not None
        ]

        periodic = [m for m in measurements if is_periodic_or_unknown(m)]
        one_off = [m for m in measurements if not is_periodic_or_unknown(m)]
        periodic.sort(
            key=lambda m: timestamp_sort_value(m.get("stop_time") or m.get("start_time")),
            reverse=True,
        )
        one_off.sort(
            key=lambda m: timestamp_sort_value(m.get("start_time")),
            reverse=True,
        )

        seen_measurements: set[int] = set()
        for measurement in periodic + one_off:
            if pairs and all(pair_saturated(af, source, target) for source, target in pairs):
                logging.info("%s: se alcanza el límite de %d ejecuciones totales en todas las parejas.", target_ip, max_mediciones)
                break

            msm_id = as_int(measurement.get("id"))
            if msm_id is None or msm_id in seen_measurements:
                continue
            seen_measurements.add(msm_id)

            measurement_probes = measurement_probe_ids(measurement)
            selected = sorted(
                candidate_probe_ids if measurement_probes is None
                else candidate_probe_ids.intersection(measurement_probes)
            )
            if not selected:
                continue

            for offset in range(0, len(selected), PROBE_BATCH_SIZE):
                batch = selected[offset:offset + PROBE_BATCH_SIZE]
                key = checkpoint_key("existing", msm_id, batch, start, stop)
                if key in completed:
                    continue
                if key in failed_at_start:
                    # No se bloquea el recorrido principal con un lote que ya
                    # falló anteriormente. Se conserva su contexto para el final.
                    deferred_batches.append((target_ip, af, target_nodes, measurement, batch, key))
                    continue
                process_batch(target_ip, af, target_nodes, measurement, batch, key)

    # Segunda fase: los lotes que ya estaban marcados como fallidos se reintentan
    # una vez terminado el recorrido completo de las mediciones recuperables.
    if deferred_batches:
        logging.info(
            "Comienza la fase final de reintentos: %d lotes pendientes.",
            len(deferred_batches),
        )
        for retry_index, (target_ip, af, target_nodes, measurement, batch, key) in enumerate(deferred_batches, 1):
            logging.info("Reintento final %d/%d.", retry_index, len(deferred_batches))
            process_batch(target_ip, af, target_nodes, measurement, batch, key, retry=True)
    else:
        logging.info("No hay lotes fallidos anteriores que requieran reintento final.")

    logging.info("Resultados nuevos recuperados en esta ejecución: %d.", total_inserted)
    return total_inserted

def row_key(row: dict[str, Any]) -> tuple[str, ...]:
    # Conserva también nodos destino distintos que compartan la misma IP.
    return (
        clean(row.get("measurement_id")), clean(row.get("probe_id")),
        clean(row.get("timestamp")), clean(row.get("target_ip")),
        clean(row.get("target_node_id")), clean(row.get("execution_index")),
    )


def load_checkpoint_document() -> dict[str, Any]:
    if not CHECKPOINT_FILE.exists():
        return {}
    try:
        data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        # Descarta posibles fallos de la antigua rama AWS para que no bloqueen
        # la finalización de la extracción exclusivamente RIPE Atlas.
        data["failed"] = [key for key in data.get("failed", []) if not str(key).startswith("aws|")]
        return data
    except (OSError, json.JSONDecodeError, TypeError):
        logging.warning("No se pudo leer %s; el progreso del checkpoint no estará disponible.", CHECKPOINT_FILE)
        return {}


def record_failed_checkpoint(key: str) -> None:
    state = load_checkpoint_document()
    failed = set(state.get("failed", []))
    failed.add(key)
    state["failed"] = sorted(failed)
    temporary = CHECKPOINT_FILE.with_suffix(CHECKPOINT_FILE.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CHECKPOINT_FILE)


def clear_failed_checkpoint(key: str) -> None:
    state = load_checkpoint_document()
    failed = set(state.get("failed", []))
    if key in failed:
        failed.remove(key)
        state["failed"] = sorted(failed)
        temporary = CHECKPOINT_FILE.with_suffix(CHECKPOINT_FILE.suffix + ".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(CHECKPOINT_FILE)


def load_checkpoints() -> set[str]:
    """Carga las peticiones completadas correctamente en ejecuciones previas."""
    return set(load_checkpoint_document().get("completed", []))


def save_checkpoints(
    completed: set[str], *, start: str | None = None,
    stop: str | None = None, run_complete: bool | None = None,
) -> None:
    """Guarda progreso y ventana temporal de forma atómica."""
    state = load_checkpoint_document()
    state["completed"] = sorted(completed)
    if start is not None:
        state["window_start"] = start
    if stop is not None:
        state["window_stop"] = stop
    if run_complete is not None:
        state["run_complete"] = run_complete
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT_FILE.with_suffix(CHECKPOINT_FILE.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CHECKPOINT_FILE)


def resume_or_create_window(days: int) -> tuple[str, str]:
    """Reutiliza la misma ventana si la ejecución anterior quedó interrumpida."""
    state = load_checkpoint_document()
    if (not state.get("run_complete", True)
            and as_int(state.get("days")) == days
            and state.get("window_start") and state.get("window_stop")):
        logging.info("Reanudando la ventana temporal anterior almacenada en el checkpoint.")
        return str(state["window_start"]), str(state["window_stop"])
    start, stop = make_time_window(days)
    save_checkpoints(set(), start=start, stop=stop, run_complete=False)
    state = load_checkpoint_document()
    state["days"] = days
    temporary = CHECKPOINT_FILE.with_suffix(CHECKPOINT_FILE.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CHECKPOINT_FILE)
    return start, stop


def checkpoint_key(
    kind: str, measurement_id: int, probe_ids: list[int], start: str, stop: str,
) -> str:
    """Usa el formato legacy para que el checkpoint anterior siga siendo válido."""
    probes = ",".join(map(str, sorted(set(probe_ids))))
    return f"{kind}|{measurement_id}|{probes}|{start}|{stop}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recupera mediciones ICMP existentes de RIPE Atlas; no crea mediciones nuevas.")
    parser.add_argument("--dias", type=int, default=364, help="Días de histórico (1-364; por defecto: 364).")
    parser.add_argument("--lote-probes", type=int, default=PROBE_BATCH_SIZE, help="Probes por petición de resultados (por defecto: 15).")
    parser.add_argument("--max-mediciones", type=int, default=MAX_MEDICIONES, help="Máximo de ejecuciones totales por pareja landmark-target (por defecto: 5).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Muestra información de depuración.")
    return parser.parse_args()


def main() -> int:
    global PROBE_BATCH_SIZE, MAX_MEDICIONES
    args = parse_args()
    configure_logging(args.verbose)
    if not 1 <= args.dias <= 364:
        logging.error("--dias debe estar comprendido entre 1 y 364.")
        return 2
    if not 1 <= args.lote_probes <= 50:
        logging.error("--lote-probes debe estar comprendido entre 1 y 50.")
        return 2
    if args.max_mediciones < 1:
        logging.error("--max-mediciones debe ser como mínimo 1.")
        return 2

    PROBE_BATCH_SIZE = args.lote_probes
    MAX_MEDICIONES = args.max_mediciones
    client = None
    connection = None
    try:
        logging.info("Base de datos SQLite: %s", OUTPUT_FILE)
        connection = open_database()
        landmarks, targets = read_nodes()
        client = AtlasClient(load_api_key())
        start, stop = resume_or_create_window(args.dias)

        checkpoint_state = load_checkpoint_document()
        checkpoint_state.pop("max_mediciones_nuevas", None)
        checkpoint_state["max_mediciones"] = MAX_MEDICIONES
        temporary = CHECKPOINT_FILE.with_suffix(CHECKPOINT_FILE.suffix + ".tmp")
        temporary.write_text(
            json.dumps(checkpoint_state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(CHECKPOINT_FILE)

        logging.info("Ventana UTC: %s -> %s (%d días).", start, stop, args.dias)
        logging.info(
            "Límite: máximo %d ejecuciones totales por pareja, "
            "contando conjuntamente todo el histórico y las incorporaciones nuevas.",
            MAX_MEDICIONES,
        )
        logging.info(
            "Filas históricas presentes en SQLite: %s.",
            f"{connection.execute(f'SELECT COUNT(*) FROM {quote_identifier(DB_TABLE)}').fetchone()[0]:,}",
        )
        logging.info(
            "Parejas con ejecuciones históricas: %s.",
            f"{len(load_pair_counts(connection)):,}",
        )

        collect_existing(
            client, connection, landmarks, targets, start, stop, MAX_MEDICIONES
        )

        total_rows = connection.execute(
            f"SELECT COUNT(*) FROM {quote_identifier(DB_TABLE)}"
        ).fetchone()[0]
        logging.info("Total de filas almacenadas en SQLite: %s.", f"{total_rows:,}")
        logging.info(
            "Parejas con ejecuciones registradas: %s.",
            f"{len(load_pair_counts(connection)):,}",
        )

        state = load_checkpoint_document()
        failed = state.get("failed", [])
        save_checkpoints(load_checkpoints(), run_complete=not bool(failed))
        if failed:
            logging.warning(
                "Extracción terminada con %d lotes pendientes; "
                "se reintentarán en la próxima ejecución.", len(failed)
            )
        else:
            logging.info("Extracción finalizada correctamente.")
        return 0

    except requests.HTTPError as exc:
        logging.error("Error HTTP de RIPE Atlas: %s", exc)
        return 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        logging.error("Error: %s", exc)
        return 1
    finally:
        if client is not None:
            client.session.close()
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
