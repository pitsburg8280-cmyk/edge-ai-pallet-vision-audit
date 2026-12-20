"""Módulo de extracción y validación de códigos (QR / barras).

Dos capas independientes:

1. Decodificación: ``pyzbar`` (si está instalado) y el detector nativo de QR de
   OpenCV como respaldo, de modo que el sistema siga operando aunque la
   dependencia nativa ``libzbar`` no exista en el dispositivo Edge.
2. Validación: verificación del dígito de control GTIN/SSCC y del formato de
   los códigos lineales para evitar registros corruptos en el ERP.

Hardware: la decodificación es intrínsecamente CPU (``pyzbar``/``zbar`` son
bibliotecas nativas sin backend CUDA), así que aquí la GPU no aporta y el
esfuerzo se pone en lo que sí reduce tiempo y RAM: **una sola pasada** sobre
una copia reducida a ``max_width`` px, con reintento a resolución completa
sólo si la primera lectura falla. El ``device`` se acepta como contexto para
que el pipeline registre en el log qué hardware se está usando.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Iterable, Iterator

import cv2
import numpy as np

from src.device import DEFAULT_MAX_WIDTH, resize_max_width

try:  # libzbar es una dependencia nativa: puede faltar en algunos Edge devices.
    from pyzbar import pyzbar as _pyzbar
except Exception:  # pragma: no cover - depende del entorno
    _pyzbar = None

GTIN_LENGTHS = (8, 12, 13, 14)
SSCC_LENGTH = 18

#: Simbologías cuyo contenido está sujeto a dígito de control GTIN.
_GTIN_SYMBOLOGIES = {"EAN8", "EAN13", "UPCA", "GTIN"}


@dataclass(frozen=True)
class BarcodeResult:
    """Código detectado en una unidad logística."""

    symbology: str
    value: str
    checksum_valid: bool | None = None
    validation: str = ""
    decoder: str = ""
    bbox: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Validación
# --------------------------------------------------------------------------- #
def gtin_check_digit(body: str) -> int:
    """Calcula el dígito verificador GTIN/SSCC (mod 10, pesos 3-1)."""
    total = 0
    for index, char in enumerate(reversed(body)):
        total += int(char) * (3 if index % 2 == 0 else 1)
    return (10 - total % 10) % 10


def validate_gtin(value: str) -> tuple[bool, str]:
    """Valida un GTIN (EAN-8, UPC-A, EAN-13, GTIN-14) con su dígito de control."""
    value = value.strip()
    if not value.isdigit() or len(value) not in GTIN_LENGTHS:
        return False, f"formato GTIN inválido ({len(value)} caracteres)"
    if gtin_check_digit(value[:-1]) != int(value[-1]):
        return False, "dígito de control GTIN incorrecto"
    return True, "GTIN válido"


def validate_sscc(value: str) -> tuple[bool, str]:
    """Valida un SSCC de 18 dígitos (etiqueta de unidad logística GS1)."""
    value = value.strip()
    if not value.isdigit() or len(value) != SSCC_LENGTH:
        return False, f"formato SSCC inválido ({len(value)} caracteres)"
    if gtin_check_digit(value[:-1]) != int(value[-1]):
        return False, "dígito de control SSCC incorrecto"
    return True, "SSCC válido"


def validate_code128(value: str) -> tuple[bool, str]:
    """Validación de formato para códigos lineales de contenido libre."""
    if not value or not value.strip():
        return False, "contenido vacío"
    if any(ord(char) < 32 or ord(char) > 126 for char in value):
        return False, "caracteres no imprimibles"
    return True, "formato Code128 válido"


def validate_code(symbology: str, value: str) -> tuple[bool | None, str]:
    """Devuelve ``(checksum_valid, mensaje)``.

    ``checksum_valid`` es ``None`` cuando el contenido es libre y no aplica una
    verificación aritmética (por ejemplo, un QR con texto o una URL).
    """
    symbology = symbology.upper()
    if symbology == "UPCE":
        # El dígito de control de UPC-E se calcula sobre el UPC-A expandido.
        return None, "UPC-E sin expansión a UPC-A (no verificable aquí)"
    if symbology in _GTIN_SYMBOLOGIES:
        return validate_gtin(value)
    if symbology in {"QRCODE", "DATAMATRIX", "PDF417", "AZTEC"}:
        if value.isdigit() and len(value) == SSCC_LENGTH:
            return validate_sscc(value)
        if value.isdigit() and len(value) in GTIN_LENGTHS:
            return validate_gtin(value)
        return None, "contenido libre (sin dígito de control aplicable)"
    if symbology in {"CODE128", "CODE39", "CODE93", "I25", "ITF"}:
        return validate_code128(value)
    return None, "simbología sin validación específica"


# --------------------------------------------------------------------------- #
# Decodificación
# --------------------------------------------------------------------------- #
def _rect_to_bbox(rect: Any) -> dict[str, int]:
    return {
        "x": int(rect.left),
        "y": int(rect.top),
        "w": int(rect.width),
        "h": int(rect.height),
    }


def _points_to_bbox(points: np.ndarray) -> dict[str, int]:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    x, y = pts[:, 0].min(), pts[:, 1].min()
    w, h = pts[:, 0].max() - x, pts[:, 1].max() - y
    return {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}


def _decode_with_pyzbar(gray: np.ndarray) -> list[BarcodeResult]:
    if _pyzbar is None:
        return []
    found: list[BarcodeResult] = []
    for symbol in _pyzbar.decode(gray):
        value = symbol.data.decode("utf-8", errors="replace").strip()
        if not value:
            continue
        found.append(
            BarcodeResult(
                symbology=str(symbol.type),
                value=value,
                decoder="pyzbar",
                bbox=_rect_to_bbox(symbol.rect),
            )
        )
    return found


def _decode_with_opencv(image: np.ndarray) -> list[BarcodeResult]:
    """Respaldo de lectura QR usando el módulo ``objdetect`` de OpenCV."""
    detector = cv2.QRCodeDetector()
    found: list[BarcodeResult] = []

    try:
        ok, decoded, points, _ = detector.detectAndDecodeMulti(image)
    except cv2.error:  # pragma: no cover - versiones antiguas de OpenCV
        ok, decoded, points = False, (), None

    if ok and decoded:
        for index, text in enumerate(decoded):
            if not text:
                continue
            bbox = None
            if points is not None and index < len(points):
                bbox = _points_to_bbox(points[index])
            found.append(
                BarcodeResult(
                    symbology="QRCODE",
                    value=text.strip(),
                    decoder="opencv",
                    bbox=bbox,
                )
            )
        return found

    text, points, _ = detector.detectAndDecode(image)
    if text:
        found.append(
            BarcodeResult(
                symbology="QRCODE",
                value=text.strip(),
                decoder="opencv",
                bbox=_points_to_bbox(points) if points is not None else None,
            )
        )
    return found


def _enhanced_variants(gray: np.ndarray) -> Iterator[np.ndarray]:
    """Variantes de realce para códigos pequeños, borrosos o con poco contraste."""
    yield cv2.convertScaleAbs(gray, alpha=1.0, beta=0)
    yield cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    yield clahe.apply(gray)
    yield cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )


def _finalize(
    results: Iterable[BarcodeResult], validate: bool = True, scale: float = 1.0
) -> list[BarcodeResult]:
    """Deduplica (conservando la mejor caja) y aplica la validación de contenido.

    ``scale`` revierte el reescalado previo al análisis para que las cajas
    queden siempre en coordenadas de la imagen original.
    """
    unique: dict[tuple[str, str], BarcodeResult] = {}
    for item in results:
        key = (item.symbology.upper(), item.value)
        current = unique.get(key)
        if current is None or (current.bbox is None and item.bbox is not None):
            unique[key] = item

    inverse = 1.0 / scale if scale and scale > 0 else 1.0
    final: list[BarcodeResult] = []
    for item in unique.values():
        bbox = item.bbox
        if bbox and inverse != 1.0:
            bbox = {key: int(round(value * inverse)) for key, value in bbox.items()}
        if not validate:
            final.append(replace(item, symbology=item.symbology.upper(), bbox=bbox))
            continue
        checksum_valid, message = validate_code(item.symbology, item.value)
        final.append(
            replace(
                item,
                symbology=item.symbology.upper(),
                checksum_valid=checksum_valid,
                validation=message,
                bbox=bbox,
            )
        )

    final.sort(key=lambda res: -(res.bbox["w"] * res.bbox["h"]) if res.bbox else 0)
    return final


def _decode(image: np.ndarray, use_opencv_fallback: bool) -> list[BarcodeResult]:
    """Una pasada de decodificación (pyzbar y, si falta, QR de OpenCV)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    results: list[BarcodeResult] = []
    if _pyzbar is not None:
        for variant in _enhanced_variants(gray):
            results = _decode_with_pyzbar(variant)
            if results:
                break

    if use_opencv_fallback and not any(res.symbology.upper() == "QRCODE" for res in results):
        results.extend(_decode_with_opencv(gray))
        if not results:
            upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            results.extend(_decode_with_opencv(upscaled))

    return results


def read_barcodes(
    image: np.ndarray,
    *,
    validate: bool = True,
    use_opencv_fallback: bool = True,
    max_width: int = DEFAULT_MAX_WIDTH,
    device: Any | None = None,
) -> list[BarcodeResult]:
    """Extrae todos los códigos presentes en la imagen.

    Estrategia Edge: se decodifica sobre una copia reducida a ``max_width`` px
    (menos RAM y menos latencia); si no hay lecturas y la imagen era mayor, se
    reintenta a resolución completa para no perder códigos pequeños.

    ``device`` es contexto de hardware (la decodificación siempre corre en CPU).
    """
    if image is None or image.size == 0:
        raise ValueError("imagen vacía o inválida")

    analysis, scale = resize_max_width(image, max_width)
    results = _decode(analysis, use_opencv_fallback)
    if scale != 1.0:
        del analysis  # el búfer reducido ya no se necesita
        if not results:
            # Plan B: el QR puede ser demasiado pequeño tras el reescalado.
            results = _decode(image, use_opencv_fallback)
            scale = 1.0

    return _finalize(results, validate, scale)


def annotate(image: np.ndarray, codes: Iterable[BarcodeResult]) -> np.ndarray:
    """Devuelve una copia con los códigos leídos resaltados (evidencia visual)."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    for code in codes:
        color = (0, 200, 0) if code.checksum_valid is not False else (0, 0, 235)
        if code.bbox:
            x, y = code.bbox["x"], code.bbox["y"]
            w, h = code.bbox["w"], code.bbox["h"]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            label_y = max(y - 8, 14)
        else:
            label_y = 18
        cv2.putText(
            canvas,
            f"{code.symbology}:{code.value}",
            (max(code.bbox["x"], 4) if code.bbox else 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas
