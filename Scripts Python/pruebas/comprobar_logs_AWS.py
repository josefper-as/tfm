
#!/usr/bin/env python3
"""
Analiza los logs de estabilidad de cuatro instancias AWS.

Archivos de entrada:
    estabilidad_landmark_america.log
    estabilidad_landmark_germany.log
    estabilidad_landmark_spain.log
    estabilidad_landmark_newzealand.log

Evalúa:
    - Sincronización horaria y servicio NTP.
    - Estado de la interfaz ens5.
    - Configuración y ruta IPv4.
    - Configuración y ruta IPv6.
    - Estabilidad de las direcciones IP públicas IPv4 e IPv6.

Estados posibles:
    estable: la condición se cumple en todas las pruebas.
    inestable: la condición solo se cumple en algunas pruebas
              o el valor cambia entre ellas.
    no apto: la condición no se cumple en ninguna prueba.

Uso:
    python comprobar_logs_AWS.py
    python comprobar_logs_AWS.py --dir "C:/ruta/a/los/logs"
"""

from pathlib import Path
import argparse
import ipaddress
import re

SCRIPT_DIR = Path(__file__).resolve().parent
LOGS_DIR = (SCRIPT_DIR / ".." / ".." / "Datos" / "originales" / "Medidas Diarias RIPE Atlas").resolve()
LOG_FILES = {
    "América": (LOGS_DIR / "estabilidad_landmark_america.log").resolve(),
    "Alemania": (LOGS_DIR / "estabilidad_landmark_germany.log").resolve(),
    "España": (LOGS_DIR / "estabilidad_landmark_spain.log").resolve(),
    "Nueva Zelanda": (LOGS_DIR / "estabilidad_landmark_newzealand.log").resolve(),
}

TEST_MARKER = "===== INICIO DE PRUEBA ====="


def extract_ip_addresses(text):
    """Extrae direcciones IP IPv4 e IPv6 de un texto."""
    addresses = []

    for token in text.split():
        token = token.strip("[](),;\"'")
        token = token.rstrip(".")

        try:
            address = ipaddress.ip_interface(token).ip
            addresses.append(address)
        except ValueError:
            try:
                addresses.append(ipaddress.ip_address(token))
            except ValueError:
                continue

    return addresses


def get_interface_info(lines):
    """Obtiene el estado y las direcciones de la interfaz ens5."""
    for line in lines:
        parts = line.split()

        if len(parts) >= 2 and parts[0] == "ens5":
            state = parts[1].upper()
            addresses = extract_ip_addresses(" ".join(parts[2:]))
            return state, addresses

    return None, []


def get_default_routes(lines):
    """Detecta las rutas predeterminadas IPv4 e IPv6."""
    ipv4_route = False
    ipv6_route = False

    for line in lines:
        if not re.match(r"^\s*default\b", line):
            continue

        addresses = extract_ip_addresses(line)

        for address in addresses:
            if address.version == 4:
                ipv4_route = True
            elif address.version == 6:
                ipv6_route = True

    return ipv4_route, ipv6_route


def get_public_ip(text, family):
    """Extrae la IP de la sección IPv4 o IPv6 pública."""
    section_name = f"===== IPv{family} PUBLICA ====="

    pattern = (
        re.escape(section_name)
        + r"(.*?)(?=^=====|\Z)"
    )

    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)

    if not match:
        return None

    for address in extract_ip_addresses(match.group(1)):
        if address.version == family:
            return str(address)

    return None


def parse_test(block):
    """Analiza un bloque correspondiente a una ejecución del log."""
    lines = block.splitlines()

    # Sincronización horaria
    clock_match = re.search(
        r"System clock synchronized:\s*(yes|no)",
        block,
        re.IGNORECASE
    )

    ntp_match = re.search(
        r"NTP service:\s*(active|inactive)",
        block,
        re.IGNORECASE
    )

    clock_ok = (
        clock_match is not None
        and clock_match.group(1).lower() == "yes"
    )

    ntp_ok = (
        ntp_match is not None
        and ntp_match.group(1).lower() == "active"
    )

    time_ok = clock_ok and ntp_ok

    # Interfaz y direcciones configuradas
    interface_state, interface_addresses = get_interface_info(lines)

    interface_ok = interface_state == "UP"

    ipv4_config = any(
        address.version == 4
        and not address.is_loopback
        for address in interface_addresses
    )

    ipv6_config = any(
        address.version == 6
        and not address.is_loopback
        and not address.is_link_local
        and not address.is_multicast
        and not address.is_unspecified
        for address in interface_addresses
    )

    # Rutas predeterminadas
    ipv4_route, ipv6_route = get_default_routes(lines)

    # Direcciones públicas
    public_ipv4 = get_public_ip(block, 4)
    public_ipv6 = get_public_ip(block, 6)

    return {
        "sincronizacion": time_ok,
        "interfaz": interface_ok,
        "ipv4": ipv4_config and ipv4_route,
        "ipv6": ipv6_config and ipv6_route,
        "public_ipv4": public_ipv4,
        "public_ipv6": public_ipv6,
    }


def split_tests(text):
    """Divide un log en sus distintas ejecuciones."""
    parts = re.split(
        r"(?=^===== INICIO DE PRUEBA =====)",
        text,
        flags=re.MULTILINE
    )

    tests = [
        part.strip()
        for part in parts
        if part.strip()
    ]

    return tests


def classify_condition(values):
    """
    Clasifica condiciones booleanas:
    - Todas True: estable.
    - Algunas True: inestable.
    - Ninguna True: no apto.
    """
    if not values or not any(values):
        return "no apto"

    if all(values):
        return "estable"

    return "inestable"


def classify_ip(values):
    """
    Comprueba que una dirección pública no cambie entre pruebas.
    """
    available = [value for value in values if value is not None]

    if not available:
        return "no apto"

    # Todas las pruebas deben contener la dirección.
    if len(available) != len(values):
        return "inestable"

    if len(set(available)) == 1:
        return "estable"

    return "inestable"


def analyze_instance(name, filepath):
    """Analiza todas las pruebas de una instancia AWS."""
    if not filepath.exists():
        print(f"\n{ name.upper() }")
        print(f"ERROR: No se encuentra el archivo {filepath.name}")
        return

    text = filepath.read_text(encoding="utf-8", errors="replace")
    blocks = split_tests(text)

    if not blocks:
        print(f"\n{ name.upper() }")
        print("ERROR: El archivo no contiene pruebas.")
        return

    tests = [parse_test(block) for block in blocks]

    rows = [
        (
            "Sincronización horaria",
            classify_condition([t["sincronizacion"] for t in tests])
        ),
        (
            "Interfaz de red (ens5)",
            classify_condition([t["interfaz"] for t in tests])
        ),
        (
            "Configuración IPv4 y ruta",
            classify_condition([t["ipv4"] for t in tests])
        ),
        (
            "Configuración IPv6 y ruta",
            classify_condition([t["ipv6"] for t in tests])
        ),
        (
            "IP pública IPv4",
            classify_ip([t["public_ipv4"] for t in tests])
        ),
        (
            "IP pública IPv6",
            classify_ip([t["public_ipv6"] for t in tests])
        ),
    ]

    print(f"\n{'=' * 65}")
    print(f"INSTANCIA: {name.upper()}")
    print(f"Archivo: {filepath.name}")
    print(f"Pruebas analizadas: {len(tests)}")
    print("=" * 65)

    print("| Aspecto | Estado |")
    print("|---|---|")

    for aspect, status in rows:
        print(f"| {aspect} | {status} |")

    if len(tests) == 1:
        print(
            "\nADVERTENCIA: Solo existe una prueba. "
            "Los estados describen esa ejecución, pero no permiten "
            "demostrar estabilidad temporal."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Analiza los logs de estabilidad de las instancias AWS."
    )

    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directorio donde se encuentran los archivos LOG."
    )

    args = parser.parse_args()

    print("\nANÁLISIS DE ESTABILIDAD DE INSTANCIAS AWS")
    print(f"Directorio: {args.dir.resolve()}")

    for name, filename in LOG_FILES.items():
        filepath = args.dir / filename
        analyze_instance(name, filepath)

    print("\nANÁLISIS FINALIZADO")


if __name__ == "__main__":
    main()
