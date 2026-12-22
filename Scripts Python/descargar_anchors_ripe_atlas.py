#!/usr/bin/env python3
"""Descarga todos los RIPE Atlas Anchors y genera CSV de inventario y candidatos.

Instalación: python -m pip install requests
Ejecución:   python descargar_anchors_ripe_atlas.py

Los candidatos son preliminares: hay que comprobar después que las mediciones reales
tienen respuestas válidas y que las coordenadas son adecuadas como referencia.
"""
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

API_URL = "https://atlas.ripe.net/api/v2/anchors/"
OUTPUT_DIR = Path(__file__).resolve().parent / "ripe_atlas_piloto"  # Carpeta de salida.
PAGE_SIZE = 1091    # 1091 son los anchors totales con los que cuenta RIPE ATLAS hasta la fecha.
TIMEOUT = 30
RETRIES = 4

FIELDS = [
    "anchor_id", "probe_id", "hostname", "fqdn", "company", "city", "country",
    "longitude", "latitude", "ip_v4", "ip_v6", "as_v4", "as_v6", "is_ipv4_only",
    "is_disabled", "is_replacement", "replaces_anchor", "date_live",
    "date_decommissioned", "hardware_version", "nic_handle", "tlsa_record",
    "probe_status", "probe_status_id", "probe_status_since", "probe_country_code",
    "probe_description", "probe_address_v4", "probe_address_v6", "probe_asn_v4",
    "probe_asn_v6", "probe_longitude", "probe_latitude", "probe_first_connected",
    "probe_last_connected", "probe_is_public", "probe_total_uptime",
    "probe_firmware_version", "probe_tags", "has_coordinates", "has_ipv4",
    "has_ipv6", "eligible_ipv4", "eligible_ipv6", "eligible_dual_stack",
    "extraction_timestamp",
]


def truth(value):
    return str(value).lower() if isinstance(value, bool) else ""


def coordinates(geometry):
    """Extrae coordenadas GeoJSON como (longitud, latitud)."""
    if not isinstance(geometry, dict):
        return None, None
    values = geometry.get("coordinates")
    if not isinstance(values, (list, tuple)) or len(values) < 2:
        return None, None
    try:
        lon, lat = float(values[0]), float(values[1])
    except (TypeError, ValueError):
        return None, None
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        return None, None
    return lon, lat


def get_json(session, url):
    for attempt in range(1, RETRIES + 1):
        try:
            response = session.get(url, timeout=TIMEOUT)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == RETRIES:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After", "")
                delay = int(retry_after) if retry_after.isdigit() else min(2 ** attempt, 20)
                print(f"HTTP {response.status_code}; reintento en {delay}s...", file=sys.stderr)
                time.sleep(delay)
                continue
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("La respuesta no es un objeto JSON.")
            return data
        except (requests.RequestException, ValueError) as exc:
            if attempt == RETRIES:
                raise RuntimeError(f"Error consultando {url}: {exc}") from exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"No se pudo consultar {url}")


def flatten(anchor, extracted_at):
    probe = anchor.get("probe")
    if not isinstance(probe, dict):
        probe = {}
    lon, lat = coordinates(anchor.get("geometry"))
    p_lon, p_lat = coordinates(probe.get("geometry"))
    status = probe.get("status")
    status = status if isinstance(status, dict) else {}

    ip4, ip6 = anchor.get("ip_v4") or "", anchor.get("ip_v6") or ""
    has_coords = lon is not None and lat is not None
    has4, has6 = bool(ip4), bool(ip6)
    connected = (status.get("name") or "").lower() == "connected"
    enabled = anchor.get("is_disabled") is False

    # Filtro inicial conservador, no prueba que haya respuestas de medición válidas.
    eligible4 = has_coords and enabled and connected and has4
    eligible6 = has_coords and enabled and connected and has6
    tags = probe.get("tags")
    tag_text = ";".join(
        str(t.get("slug") or t.get("name") or "")
        for t in tags if isinstance(t, dict)
    ) if isinstance(tags, list) else ""

    probe_id = probe.get("id")
    if probe_id is None and isinstance(anchor.get("probe"), int):
        probe_id = anchor["probe"]

    return {
        "anchor_id": anchor.get("id", ""),
        "probe_id": probe_id if probe_id is not None else "",
        "hostname": anchor.get("hostname") or "",
        "fqdn": anchor.get("fqdn") or "",
        "company": anchor.get("company") or "",
        "city": anchor.get("city") or "",
        "country": anchor.get("country") or "",
        "longitude": lon if lon is not None else "",
        "latitude": lat if lat is not None else "",
        "ip_v4": ip4, "ip_v6": ip6,
        "as_v4": anchor.get("as_v4") if anchor.get("as_v4") is not None else "",
        "as_v6": anchor.get("as_v6") if anchor.get("as_v6") is not None else "",
        "is_ipv4_only": truth(anchor.get("is_ipv4_only")),
        "is_disabled": truth(anchor.get("is_disabled")),
        "is_replacement": truth(anchor.get("is_replacement")),
        "replaces_anchor": anchor.get("replaces_anchor") if anchor.get("replaces_anchor") is not None else "",
        "date_live": anchor.get("date_live") or "",
        "date_decommissioned": anchor.get("date_decommissioned") or "",
        "hardware_version": anchor.get("hardware_version") if anchor.get("hardware_version") is not None else "",
        "nic_handle": anchor.get("nic_handle") or "",
        "tlsa_record": anchor.get("tlsa_record") or "",
        "probe_status": status.get("name") or "",
        "probe_status_id": status.get("id") if status.get("id") is not None else "",
        "probe_status_since": status.get("since") or probe.get("status_since") or "",
        "probe_country_code": probe.get("country_code") or "",
        "probe_description": probe.get("description") or "",
        "probe_address_v4": probe.get("address_v4") or "",
        "probe_address_v6": probe.get("address_v6") or "",
        "probe_asn_v4": probe.get("asn_v4") if probe.get("asn_v4") is not None else "",
        "probe_asn_v6": probe.get("asn_v6") if probe.get("asn_v6") is not None else "",
        "probe_longitude": p_lon if p_lon is not None else "",
        "probe_latitude": p_lat if p_lat is not None else "",
        "probe_first_connected": probe.get("first_connected") if probe.get("first_connected") is not None else "",
        "probe_last_connected": probe.get("last_connected") if probe.get("last_connected") is not None else "",
        "probe_is_public": truth(probe.get("is_public")),
        "probe_total_uptime": probe.get("total_uptime") if probe.get("total_uptime") is not None else "",
        "probe_firmware_version": probe.get("firmware_version") if probe.get("firmware_version") is not None else "",
        "probe_tags": tag_text,
        "has_coordinates": str(has_coords).lower(),
        "has_ipv4": str(has4).lower(),
        "has_ipv6": str(has6).lower(),
        "eligible_ipv4": str(eligible4).lower(),
        "eligible_ipv6": str(eligible6).lower(),
        "eligible_dual_stack": str(eligible4 and eligible6).lower(),
        "extraction_timestamp": extracted_at,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    extracted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session = requests.Session()
    session.headers.update({"User-Agent": "TFM-RIPE-Atlas-Anchor-Inventory/1.0",
                            "Accept": "application/json"})
    url = API_URL + f"?include=probe&page_size={PAGE_SIZE}&format=json"
    raw = []
    expected_count = None
    page = 0

    print("Descargando anchors de RIPE Atlas...")
    try:
        while url:
            parsed = urlparse(url)
            if parsed.scheme != "https" or parsed.netloc != "atlas.ripe.net":
                raise RuntimeError(f"URL de paginación inesperada: {url}")
            data = get_json(session, url)
            page += 1
            if expected_count is None:
                expected_count = data.get("count")
                print(f"Total anunciado por la API: {expected_count}")
            results = data.get("results", [])
            if not isinstance(results, list):
                raise RuntimeError("El campo 'results' no es una lista.")
            raw.extend(item for item in results if isinstance(item, dict))
            print(f"Página {page}: {len(results)} registros; acumulados: {len(raw)}")
            url = data.get("next")
            if url:
                time.sleep(0.2)
    except (RuntimeError, requests.RequestException) as exc:
        print(f"ERROR: {exc}\nNo se han generado los CSV.", file=sys.stderr)
        return 1
    finally:
        session.close()

    rows = [flatten(item, extracted_at) for item in raw]
    ipv4 = [r for r in rows if r["eligible_ipv4"] == "true"]
    ipv6 = [r for r in rows if r["eligible_ipv6"] == "true"]
    dual = [r for r in rows if r["eligible_dual_stack"] == "true"]

    write_csv(OUTPUT_DIR / "anchors_completo.csv", rows)
    write_csv(OUTPUT_DIR / "anchors_candidatos_ipv4.csv", ipv4)
    write_csv(OUTPUT_DIR / "anchors_candidatos_ipv6.csv", ipv6)
    write_csv(OUTPUT_DIR / "anchors_dual_stack.csv", dual)

    disabled = sum(r["is_disabled"] == "true" for r in rows)
    missing_coords = sum(r["has_coordinates"] != "true" for r in rows)
    has4 = sum(r["has_ipv4"] == "true" for r in rows)
    has6 = sum(r["has_ipv6"] == "true" for r in rows)
    connected = sum(r["probe_status"].lower() == "connected" for r in rows)
    summary = [
        "RESUMEN DE EXTRACCIÓN DE RIPE ATLAS ANCHORS",
        f"Fecha de extracción UTC: {extracted_at}",
        f"Total anunciado por la API: {expected_count}",
        f"Registros descargados: {len(rows)}",
        f"Anchors deshabilitados: {disabled}",
        f"Sin coordenadas válidas: {missing_coords}",
        f"Con dirección IPv4: {has4}",
        f"Con dirección IPv6: {has6}",
        f"Sondas asociadas en estado Connected: {connected}",
        "",
        "Candidatos preliminares (coordenadas válidas + anchor no deshabilitado",
        "+ sonda Connected + dirección IP presente):",
        f"IPv4: {len(ipv4)}",
        f"IPv6: {len(ipv6)}",
        f"Dual-stack: {len(dual)}",
        "",
        "Estos filtros no garantizan respuestas válidas en mediciones ni exactitud",
        "de las coordenadas. Verifica resultados reales y documenta la incertidumbre.",
    ]
    (OUTPUT_DIR / "resumen_anchors.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\nFinalizado. Archivos generados:")
    for name in ("anchors_completo.csv", "anchors_candidatos_ipv4.csv",
                 "anchors_candidatos_ipv6.csv", "anchors_dual_stack.csv",
                 "resumen_anchors.txt"):
        print(f"  {OUTPUT_DIR / name}")
    if expected_count is not None and len(rows) != expected_count:
        print(f"AVISO: la API anunció {expected_count} anchors y se descargaron {len(rows)}.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
