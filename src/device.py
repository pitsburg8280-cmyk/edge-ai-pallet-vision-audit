"""Selección centralizada de hardware (CUDA/CPU) y utilidades de memoria.

Punto único de verdad para decidir dónde corre el cómputo pesado:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Todo el pipeline (``barcode_reader``, ``defect_detector`` y ``edge_pipeline``)
consulta este módulo, de modo que el destino del cómputo se cambia en un solo
lugar. Si ``torch`` no está instalado, el sistema sigue funcionando en modo
OpenCV puro sobre CPU (degradación elegante para dispositivos de borde sin GPU).
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:  # torch es opcional: en un Edge sin GPU se opera en modo OpenCV puro.
    import torch
except Exception:  # pragma: no cover - depende del entorno
    torch = None

TORCH_AVAILABLE = torch is not None
CUDA_AVAILABLE = bool(TORCH_AVAILABLE and torch.cuda.is_available())

#: Ancho máximo (px) al que se reduce cada cuadro antes de procesarlo.
DEFAULT_MAX_WIDTH = 640

#: Preferencias aceptadas por CLI/API.
DEVICE_CHOICES = ("auto", "cuda", "cpu")

_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class DeviceInfo:
    """Descripción legible del hardware seleccionado."""

    kind: str
    name: str
    torch_version: str | None = None
    cuda_version: str | None = None
    total_memory_mb: float | None = None
    compute_capability: str | None = None

    @property
    def is_cuda(self) -> bool:
        return self.kind == "cuda"

    def describe(self) -> str:
        if self.kind == "opencv":
            return "OpenCV/CPU (torch no instalado)"
        if self.kind == "cpu":
            return f"CPU ({self.name}) | torch {self.torch_version}"
        memory = f" | {self.total_memory_mb / 1024:.1f} GB" if self.total_memory_mb else ""
        capability = f" | sm_{self.compute_capability}" if self.compute_capability else ""
        return (
            f"{self.name} (cuda {self.cuda_version}){capability}{memory} "
            f"| torch {self.torch_version}"
        )


def select_device(prefer: str = "auto") -> Any:
    """Devuelve un ``torch.device`` (o ``None`` si torch no está instalado).

    ``prefer``: ``auto`` (CUDA si existe), ``cuda`` (falla si no hay GPU) o
    ``cpu`` (fuerza el modo clásico de OpenCV).
    """
    if not TORCH_AVAILABLE:
        return None

    prefer = (prefer or "auto").strip().lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("cuda", "gpu"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Se solicitó --device cuda pero torch.cuda.is_available() es False. "
                "Verifica el controlador NVIDIA y que la rueda instalada sea CUDA."
            )
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_device(prefer: str = "auto") -> Any:
    """Igual que :func:`select_device` pero cachea el resultado por preferencia."""
    key = (prefer or "auto").strip().lower()
    if key not in _CACHE:
        _CACHE[key] = select_device(key)
    return _CACHE[key]


def device_info(device: Any | None) -> DeviceInfo:
    """Resume en texto el hardware asociado a ``device``."""
    if device is None or not TORCH_AVAILABLE:
        return DeviceInfo(kind="opencv", name="OpenCV")

    index = device.index or 0 if device.type == "cuda" else None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(index)
        return DeviceInfo(
            kind="cuda",
            name=properties.name,
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            total_memory_mb=properties.total_memory / (1024**2),
            compute_capability=f"{properties.major}{properties.minor}",
        )
    return DeviceInfo(kind="cpu", name=os.cpu_count() and f"{os.cpu_count()} hilos" or "cpu",
                      torch_version=torch.__version__)


def log_device(device: Any | None, prefix: str = "[hardware]") -> DeviceInfo:
    """Imprime en consola el dispositivo en uso y devuelve su descripción."""
    info = device_info(device)
    print(f"{prefix} dispositivo: {info.describe()}", flush=True)
    return info


def empty_cache() -> None:
    """Libera la caché del asignador de CUDA (no-op sin GPU)."""
    if CUDA_AVAILABLE:
        torch.cuda.empty_cache()


def release_memory(*objects: Any, collect: bool = True) -> None:
    """Elimina las referencias recibidas y libera memoria del dispositivo.

    Se usa al cerrar cada lote para que el RSS de un Edge no crezca entre
    turnos: ``del`` de los tensores/cuadros + ``gc`` + ``cuda.empty_cache()``.
    """
    for obj in objects:
        del obj
    if collect:
        gc.collect()
    empty_cache()


def resize_max_width(
    image: np.ndarray, max_width: int = DEFAULT_MAX_WIDTH
) -> tuple[np.ndarray, float]:
    """Redimensiona manteniendo la relación de aspecto, con ``max_width`` de tope.

    Devuelve ``(imagen, escala)``; ``escala == 1.0`` cuando no hubo cambios.
    Es el primer paso de todo procesamiento: menos píxeles = menos RAM y menos
    ciclos de CPU/GPU por cuadro.
    """
    if image is None or image.size == 0:
        raise ValueError("imagen vacía o inválida")
    height, width = image.shape[:2]
    if max_width <= 0 or width <= max_width:
        return image, 1.0
    scale = max_width / float(width)
    size = (max_width, max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def configure_torch() -> None:
    """Ajustes globales de rendimiento cuando CUDA está disponible."""
    if not CUDA_AVAILABLE:
        return
    # Los tamaños de entrada son fijos (640 px): conviene el autotuner de cuDNN.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
