
#!/usr/bin/env python3

import csv
import re
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ENTRADA = Path("nodos.csv")
PAQUETES = 3
TIMEOUT_SEGUNDOS = 2

REGIONES_AWS = {
    "eu-central-1": "DE",
    "eu-south-2": "ES",
    "us-west-1": "US",
    "ap-southeast-6": "NZ",
}


def obtener_region_aws():
    """Obtiene la región de la instancia EC2 mediante IMDSv2."""

    try:
        token = subprocess.run(
            [
                "curl", "-s", "-f", "-X", "PUT",
                "http://169.254.169.254/latest/api/token",
                "-H", "X-aws-ec2-metadata-token-ttl-seconds: 21600"
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        ).stdout.strip()

        region = subprocess.run(
            [
                "curl", "-s", "-f",
                "http://169.254.169.254/latest/meta-data/placement/region",
                "-H", f"X-aws-ec2-metadata-token: {token}"
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        ).stdout.strip()

    except (subprocess.SubprocessError, OSError) as error:
        raise RuntimeError(
            "No se pudo obtener la región AWS mediante los metadatos EC2."
        ) from error

    if region not in REGIONES_AWS:
        raise RuntimeError(
            f"Región AWS no reconocida: {region}. "
            f"Regiones admitidas: {', '.join(REGIONES_AWS)}"
        )

    return region, REGIONES_AWS[region]


def es_true(valor):
    return str(valor).strip().lower() in {"true", "1", "yes", "si", "sí"}


def medir(ip, familia):
    if familia == "IPv4":
        comando = [
            "ping", "-n", "-c", str(PAQUETES),
            "-W", str(TIMEOUT_SEGUNDOS), ip
        ]
    elif familia == "IPv6":
        comando = [
            "ping", "-6", "-n", "-c", str(PAQUETES),
            "-W", str(TIMEOUT_SEGUNDOS), ip
        ]
    else:
        return {
            "paquetes_enviados": 0,
            "paquetes_recibidos": 0,
            "perdida_pct": "",
            "rtt_min_ms": "",
            "rtt_avg_ms": "",
            "rtt_max_ms": "",
            "estado": "familia_no_reconocida"
        }

    try:
        resultado = subprocess.run(
            comando,
            capture_output=True,
            text=True,
            timeout=PAQUETES * TIMEOUT_SEGUNDOS + 5
        )
    except subprocess.TimeoutExpired:
        return {
            "paquetes_enviados": PAQUETES,
            "paquetes_recibidos": 0,
            "perdida_pct": 100.0,
            "rtt_min_ms": "",
            "rtt_avg_ms": "",
            "rtt_max_ms": "",
            "estado": "timeout"
        }

    texto = resultado.stdout + "\n" + resultado.stderr

    enviados = recibidos = 0
    perdida = ""
    rtt_min = rtt_avg = rtt_max = ""

    m = re.search(
        r"(\d+)\s+packets transmitted,\s+(\d+)\s+"
        r"(?:packets )?received,\s+([\d.]+)%\s+packet loss",
        texto
    )

    if m:
        enviados, recibidos = int(m.group(1)), int(m.group(2))
        perdida = float(m.group(3))

    m = re.search(
        r"(?:rtt|round-trip).*?=\s*([\d.]+)/([\d.]+)/([\d.]+)",
        texto
    )

    if m:
        rtt_min, rtt_avg, rtt_max = map(float, m.groups())

    estado = "respuesta" if recibidos > 0 else "sin_respuesta"

    if resultado.returncode not in (0, 1):
        estado = f"error_ping_{resultado.returncode}"

    return {
        "paquetes_enviados": enviados,
        "paquetes_recibidos": recibidos,
        "perdida_pct": perdida,
        "rtt_min_ms": rtt_min,
        "rtt_avg_ms": rtt_avg,
        "rtt_max_ms": rtt_max,
        "estado": estado
    }


def main():
    region, pais = obtener_region_aws()

    fecha = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    nombre_nodo = socket.gethostname()

    salida = Path(f"{fecha}_mediciones_AWS_{pais}.csv")

    if salida.exists():
        raise FileExistsError(
            f"El fichero {salida} ya existe. "
            "Se cancela la ejecución para evitar sobrescribir mediciones."
        )

    with ENTRADA.open("r", newline="", encoding="utf-8-sig") as f:
        nodos = csv.DictReader(f)
        columnas = nodos.fieldnames or []

        requeridas = {"target", "ip", "familia"}
        faltan = requeridas - set(columnas)

        if faltan:
            raise ValueError(
                f"Faltan columnas en nodos.csv: {', '.join(sorted(faltan))}"
            )

        targets = [
            fila for fila in nodos
            if es_true(fila.get("target", ""))
            and fila.get("ip", "").strip()
        ]

    campos = [
        "timestamp_utc", "nodo_aws", "target_ip", "familia",
        "paquetes_enviados", "paquetes_recibidos", "perdida_pct",
        "rtt_min_ms", "rtt_avg_ms", "rtt_max_ms", "estado"
    ]

    print("=" * 55)
    print("MEDICIONES AWS")
    print("=" * 55)
    print(f"Región AWS: {region}")
    print(f"País: {pais}")
    print(f"Nodo: {nombre_nodo}")
    print(f"Targets: {len(targets)}")
    print(f"Fichero de salida: {salida}")
    print("=" * 55)

    with salida.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=campos)
        escritor.writeheader()

        for fila in targets:
            ip = fila["ip"].strip()
            familia = fila["familia"].strip()
            timestamp = datetime.now(timezone.utc).isoformat()

            datos = medir(ip, familia)

            escritor.writerow({
                "timestamp_utc": timestamp,
                "nodo_aws": nombre_nodo,
                "target_ip": ip,
                "familia": familia,
                **datos
            })

            f.flush()
            print(f"{familia} {ip}: {datos['estado']}")

    print("\nEjecución finalizada.")


if __name__ == "__main__":
    main()
