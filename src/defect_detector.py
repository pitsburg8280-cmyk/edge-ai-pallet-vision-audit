"""Lógica de visión artificial (OpenCV/CNN) para detectar mermas en palés.

Pipeline de integridad con dos backends intercambiables:

* **CUDA (torch)** — el cómputo pesado (desenfoque gaussiano, Laplaciano,
  *blackhat* morfológico, filtros de caja, dilatación y la inferencia de la CNN)
  corre como tensores en la GPU. Es el modo por defecto cuando la tarjeta
  NVIDIA está disponible.
* **OpenCV (CPU)** — mismas operaciones con las funciones optimizadas de
  OpenCV. Se usa cuando no hay GPU o cuando se fuerza ``--device cpu``.

Ambos backends calculan **los mismos puntajes** a partir de tres señales:

* **Humedad / manchas:** superficie claramente más oscura que el palé.
* **Deformación:** solidez y ocupación del contorno del palé.
* **Daño superficial:** micro-anomalías (astillas) y grietas alargadas.

Las zonas con alta densidad de bordes (etiquetas, textos, códigos) y los
rectángulos de códigos ya leídos se excluyen: no son daño del palé.

Memoria: cada cuadro se reduce a ``max_width`` px (640 por defecto) antes de
tocar un solo tensor y el búfer se libera al cerrar el lote, de modo que el
consumo de RAM/VRAM no crece entre turnos.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from src.device import (
    DEFAULT_MAX_WIDTH,
    TORCH_AVAILABLE,
    empty_cache,
    release_memory,
    resize_max_width,
    resolve_device,
)

try:  # torch es opcional (modo OpenCV puro sin GPU).
    import torch
    import torch.nn.functional as torch_functional
except Exception:  # pragma: no cover - depende del entorno
    torch = None
    torch_functional = None

DEFAULT_THRESHOLDS: dict[str, float] = {
    # Humedad: fracción de superficie oscura tolerada y rango de puntuación.
    "moisture_tolerance": 0.008,
    "moisture_span": 0.06,
    # Deformación: solidez mínima esperada del contorno.
    "solidity_floor": 0.90,
    "deformation_span": 0.15,
    # Daño superficial: fracción de área con anomalías tolerada.
    "damage_tolerance": 0.02,
    "damage_span": 0.06,
    # Gobierno de la decisión.
    "review_score": 0.30,
    "reject_score": 0.55,
    "finding_min_score": 0.20,
}

GRADE_LABELS = {"OK": "Sano", "REVIEW": "Revisar", "REJECT": "Rechazar"}

#: Diferencia mínima con el color del piso del muelle para considerar primer plano.
BACKGROUND_DELTA = 30.0

#: Nombres de clase que, en un modelo YOLO, representan una merma.
DEFECT_CLASS_HINTS = (
    "defect",
    "damage",
    "damaged",
    "wet",
    "humidity",
    "crack",
    "broken",
    "deform",
    "shrink",
)


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _severity(score: float) -> str:
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def _noise_sigma(values: np.ndarray, stride: int = 4) -> float:
    """Estimación robusta del ruido (MAD) sobre una muestra de la señal."""
    if values.size == 0:
        return 0.0
    sample = values[::stride] if values.size > 4096 else values
    median = float(np.median(sample))
    return 1.4826 * float(np.median(np.abs(sample - median)))


def _normalize_box(region: Sequence[int] | Mapping[str, int]) -> tuple[int, int, int, int] | None:
    """Normaliza una caja ``(x, y, w, h)`` o ``{"x","y","w","h"}``."""
    if isinstance(region, Mapping):
        try:
            return (int(region["x"]), int(region["y"]), int(region["w"]), int(region["h"]))
        except (KeyError, TypeError, ValueError):
            return None
    try:
        values = list(region)[:4]
    except TypeError:
        return None
    if len(values) < 4:
        return None
    try:
        x, y, width, height = (int(value) for value in values)
    except (TypeError, ValueError):
        return None
    return x, y, width, height


def _gaussian_kernel(ksize: int) -> np.ndarray:
    """Kernel gaussiano 1D idéntico al que usa ``cv2.GaussianBlur(size, 0)``."""
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    return cv2.getGaussianKernel(ksize, sigma).astype(np.float32).ravel()


#: Laplaciano 3x3 que OpenCV usa para ``Laplacian(ksize=3)`` (verificado 1:1).
LAPLACIAN_KERNEL = np.array([[2, 0, 2], [0, -8, 0], [2, 0, 2]], np.float32)


# --------------------------------------------------------------------------- #
# Backends de operaciones de imagen
# --------------------------------------------------------------------------- #
class CpuImageOps:
    """Operaciones de imagen con OpenCV sobre CPU."""

    kind = "cpu"

    def blur(self, gray: np.ndarray, ksize: int) -> np.ndarray:
        return cv2.GaussianBlur(gray, (ksize, ksize), 0).astype(np.float32)

    def laplacian_abs(self, gray: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
        smooth = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
        return np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3))

    def blackhat(self, gray: np.ndarray, ksize: int) -> np.ndarray:
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.morphologyEx(
            smooth, cv2.MORPH_BLACKHAT, np.ones((ksize, ksize), np.uint8)
        ).astype(np.float32)

    def box_mean(self, mask: np.ndarray, ksize: int) -> np.ndarray:
        return cv2.boxFilter(mask.astype(np.float32), -1, (ksize, ksize), normalize=True)

    def dilate(self, mask: np.ndarray, ksize: int) -> np.ndarray:
        return cv2.dilate(mask, np.ones((ksize, ksize), np.uint8))


class TorchImageOps:
    """Operaciones de imagen con tensores en el dispositivo (GPU/CPU de torch)."""

    kind = "torch"

    def __init__(self, device: Any) -> None:
        self.device = device
        self.kind = f"torch:{device.type}"
        self._kernels: dict[tuple[str, int], Any] = {}

    # -- puente numpy <-> tensor ------------------------------------------ #
    def _to_tensor(self, array: np.ndarray) -> Any:
        contiguous = np.ascontiguousarray(array, dtype=np.float32)
        tensor = torch.from_numpy(contiguous).to(self.device, non_blocking=True)
        return tensor.view(1, 1, *contiguous.shape)

    @staticmethod
    def _to_numpy(tensor: Any) -> np.ndarray:
        return tensor.view(tensor.shape[-2], tensor.shape[-1]).to("cpu").numpy()

    def _separable(self, size: int) -> tuple[Any, Any]:
        key = ("gaussian", size)
        if key not in self._kernels:
            weights = torch.from_numpy(_gaussian_kernel(size)).to(self.device)
            self._kernels[key] = (
                weights.view(1, 1, 1, size),
                weights.view(1, 1, size, 1),
            )
        return self._kernels[key]

    # -- operaciones ------------------------------------------------------- #
    def blur(self, gray: np.ndarray, ksize: int) -> np.ndarray:
        tensor = self._to_tensor(gray)
        horizontal, vertical = self._separable(ksize)
        pad = ksize // 2
        out = torch_functional.conv2d(tensor, horizontal, padding=(0, pad))
        out = torch_functional.conv2d(out, vertical, padding=(pad, 0))
        return self._to_numpy(out)

    def laplacian_abs(self, gray: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
        tensor = self._to_tensor(gray)
        horizontal, vertical = self._separable(blur_ksize)
        pad = blur_ksize // 2
        smooth = torch_functional.conv2d(tensor, horizontal, padding=(0, pad))
        smooth = torch_functional.conv2d(smooth, vertical, padding=(pad, 0))
        key = ("laplacian", 3)
        if key not in self._kernels:
            self._kernels[key] = (
                torch.from_numpy(LAPLACIAN_KERNEL).to(self.device).view(1, 1, 3, 3)
            )
        out = torch_functional.conv2d(smooth, self._kernels[key], padding=1)
        return self._to_numpy(out.abs())

    def blackhat(self, gray: np.ndarray, ksize: int) -> np.ndarray:
        # Cierre morfológico = erosión(dilatación(x)); en tensores es
        # max_pool2d (dilatación) y su negación para la erosión.
        tensor = self._to_tensor(gray)
        horizontal, vertical = self._separable(3)
        tensor = torch_functional.conv2d(tensor, horizontal, padding=(0, 1))
        tensor = torch_functional.conv2d(tensor, vertical, padding=(1, 0))

        pad = ksize // 2
        dilated = torch_functional.max_pool2d(tensor, ksize, 1, pad)
        closed = -torch_functional.max_pool2d(-dilated, ksize, 1, pad)
        return self._to_numpy(closed - tensor)

    def box_mean(self, mask: np.ndarray, ksize: int) -> np.ndarray:
        tensor = self._to_tensor(mask)
        out = torch_functional.avg_pool2d(tensor, ksize, 1, ksize // 2)
        return self._to_numpy(out)

    def dilate(self, mask: np.ndarray, ksize: int) -> np.ndarray:
        tensor = self._to_tensor(mask)
        out = torch_functional.max_pool2d(tensor, ksize, 1, ksize // 2)
        return np.clip(self._to_numpy(out), 0, 255).astype(np.uint8)


def build_image_ops(device: Any) -> CpuImageOps | TorchImageOps:
    """Elige backend: tensores en GPU cuando hay CUDA; OpenCV en otro caso."""
    if device is not None and getattr(device, "type", "cpu") == "cuda" and TORCH_AVAILABLE:
        return TorchImageOps(device)
    return CpuImageOps()


# --------------------------------------------------------------------------- #
# Modelos de defectos
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DefectFinding:
    code: str
    label: str
    score: float
    severity: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score"] = round(self.score, 4)
        return payload


@dataclass
class IntegrityReport:
    """Resultado de la auditoría de integridad de un palé."""

    score: float
    grade: str
    findings: list[DefectFinding]
    metrics: dict[str, float]
    engine: str
    device: str = "cpu"
    overlays: list[tuple[str, np.ndarray, tuple[int, int, int]]] = field(
        default_factory=list, repr=False, compare=False
    )

    @property
    def grade_label(self) -> str:
        return GRADE_LABELS.get(self.grade, self.grade)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "grade": self.grade,
            "grade_label": self.grade_label,
            "engine": self.engine,
            "device": self.device,
            "findings": [finding.to_dict() for finding in self.findings],
            "metrics": {key: round(float(value), 4) for key, value in self.metrics.items()},
        }


class YoloDefectModel:
    """Detector de mermas con Ultralytics YOLO, ejecutado en ``device``."""

    def __init__(self, model_path: str | Path, device: Any) -> None:
        from ultralytics import YOLO  # import perezoso: sólo si hay modelo

        self.path = Path(model_path)
        self.model = YOLO(str(self.path))
        self.device = device
        self.device_arg = getattr(device, "type", "cpu")
        self.names: dict[int, str] = dict(getattr(self.model, "names", {}) or {})

    def probability(self, bgr: np.ndarray) -> float | None:
        results = self.model.predict(
            source=bgr,
            device=self.device_arg,
            imgsz=640,
            conf=0.25,
            verbose=False,
        )
        best: float | None = None
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            for class_id, confidence in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                name = str(self.names.get(int(class_id), class_id)).lower()
                is_defect = any(hint in name for hint in DEFECT_CLASS_HINTS) or (
                    len(self.names) <= 2 and int(class_id) == 1
                )
                if is_defect:
                    best = max(best or 0.0, float(confidence))
        return None if best is None else _clamp01(best)


def load_model(model_path: str | Path | None, device: Any, *, use_model: bool = True):
    """Carga el mejor backend disponible para el modelo indicado.

    Prioridad: Ultralytics YOLO (.pt/.onnx, GPU) → ONNX Runtime (CPU) → None.
    """
    if not use_model or not model_path:
        return None
    path = Path(model_path)
    if not path.is_file():
        return None

    if path.suffix.lower() in {".pt", ".onnx"}:
        try:
            return YoloDefectModel(path, device)
        except Exception:
            pass

    if path.suffix.lower() == ".onnx":
        try:
            import onnxruntime as ort

            return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class PalletDefectDetector:
    """Auditor de integridad para palés y embalajes en muelle."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        thresholds: dict[str, float] | None = None,
        *,
        use_model: bool = True,
        device: str | Any = "auto",
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> None:
        self.thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.model_path = Path(model_path) if model_path else None
        self.device = device if not isinstance(device, str) else resolve_device(device)
        self.max_width = max_width
        self.ops = build_image_ops(self.device)

        self._model = load_model(self.model_path, self.device, use_model=use_model)
        self._yolo: YoloDefectModel | None = (
            self._model if isinstance(self._model, YoloDefectModel) else None
        )
        self._session = None if self._yolo else self._model

    # -- descriptores ------------------------------------------------------ #
    @property
    def device_kind(self) -> str:
        return getattr(self.device, "type", "cpu") if self.device is not None else "cpu"

    def close(self) -> None:
        """Suelta el modelo y el contexto de CUDA (fin de turno)."""
        self._yolo = None
        self._session = None
        self._model = None
        release_memory(collect=True)
        empty_cache()

    @property
    def engine(self) -> str:
        if self._yolo is not None:
            return f"heuristics+yolo:{self.model_path.name}@{self.device_kind}"
        if self._session is not None:
            return f"heuristics+onnx:{self.model_path.name}"
        return f"heuristics@{self.device_kind}"

    # -- API pública ------------------------------------------------------- #
    def analyze(
        self,
        image: np.ndarray,
        ignore_regions: Sequence[Sequence[int] | Mapping[str, int]] | None = None,
        *,
        release: bool = True,
    ) -> IntegrityReport:
        """Audita un cuadro.

        ``ignore_regions`` acepta cajas ``(x, y, w, h)`` o ``{"x","y","w","h"}``
        que no deben evaluarse como daño (por ejemplo, la etiqueta con el
        código ya identificado).
        """
        if image is None or getattr(image, "size", 0) == 0:
            raise ValueError("imagen vacía o inválida")

        bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # Paso 1 de RAM: reducir antes de crear cualquier tensor.
        bgr, scale = resize_max_width(bgr, self.max_width)

        scaled_regions = None
        if ignore_regions:
            if scale != 1.0:
                scaled_regions = [
                    tuple(int(round(value * scale)) for value in box)
                    for box in (self._normalize_region(region) for region in ignore_regions)
                    if box is not None
                ]
            else:
                scaled_regions = list(ignore_regions)

        roi_mask, contour = self._segment_pallet(bgr)
        interior = self._interior_mask(roi_mask)
        ignore = self._ignore_mask(bgr.shape, scaled_regions)
        area = interior & ~ignore

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        textured = self._texture_mask(gray)

        scores: dict[str, float] = {}
        metrics: dict[str, float] = {}
        overlays: list[tuple[str, np.ndarray, tuple[int, int, int]]] = []

        moisture, moisture_metrics, moisture_overlays = self._moisture_score(bgr, area, textured)
        scores["humidity"] = moisture
        metrics.update(moisture_metrics)
        overlays.extend(moisture_overlays)

        deformation, deformation_metrics = self._deformation_score(contour)
        scores["deformation"] = deformation
        metrics.update(deformation_metrics)

        damage, damage_metrics, damage_overlays = self._surface_damage_score(gray, area, textured)
        scores["surface_damage"] = damage
        metrics.update(damage_metrics)
        overlays.extend(damage_overlays)

        model_probability = self._model_probability(bgr)
        if model_probability is not None:
            scores["cnn"] = model_probability
            metrics["cnn_probability"] = model_probability

        metrics.update(self._capture_quality(gray, area))

        if contour is not None:
            overlays.insert(0, ("pallet_roi", contour, (255, 200, 0)))

        if scale != 1.0 and overlays:
            inverse = 1.0 / scale
            overlays = [
                (label, (shape.astype(np.float32) * inverse).astype(np.int32), color)
                for label, shape, color in overlays
            ]

        overall = self._combine(scores)
        report = IntegrityReport(
            score=overall,
            grade=self._grade(overall),
            findings=self._build_findings(scores),
            metrics=metrics,
            engine=self.engine,
            device=self.device_kind,
            overlays=overlays,
        )

        if release:
            # Se sueltan los búferes del cuadro; la caché de CUDA se vacía al
            # cerrar el lote desde el pipeline (empty_cache por lote).
            release_memory(
                gray, textured, area, roi_mask, interior, ignore, bgr, collect=False
            )
        return report

    def annotate(self, image: np.ndarray, report: IntegrityReport) -> np.ndarray:
        """Dibuja la evidencia visual de la auditoría."""
        canvas = image.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        colors = {"humidity": (0, 140, 255), "crack": (255, 0, 200)}
        for label, contour, color in report.overlays:
            cv2.drawContours(canvas, [contour], -1, color, 2)
            if label == "pallet_roi":
                continue
            x, y, _, _ = cv2.boundingRect(contour)
            cv2.putText(
                canvas,
                label,
                (x, max(y - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colors.get(label, color),
                1,
                cv2.LINE_AA,
            )

        color = {"OK": (0, 190, 0), "REVIEW": (0, 200, 255), "REJECT": (0, 0, 235)}[report.grade]
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (25, 25, 25), -1)
        cv2.putText(
            canvas,
            f"{report.grade_label.upper()}  score={report.score:.2f}  "
            f"{report.engine}  [{report.device}]",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2 if report.grade != "OK" else 1,
            cv2.LINE_AA,
        )
        return canvas

    # -- Segmentación ------------------------------------------------------ #
    @staticmethod
    def _normalize_region(
        region: Sequence[int] | Mapping[str, int],
    ) -> tuple[int, int, int, int] | None:
        return _normalize_box(region)

    def _segment_pallet(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Aísla el palé del fondo del muelle.

        Se compara cada píxel con el color dominante del borde del cuadro (el
        piso) usando el canal que más difiere: una mancha de humedad oscura
        sigue difiriendo del piso aunque su gris se parezca. Si el resultado no
        es plausible, se retrocede al umbralado de Otsu.
        """
        height, width = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        border = np.concatenate(
            [
                bgr[:8].reshape(-1, 3),
                bgr[-8:].reshape(-1, 3),
                bgr[:, :8].reshape(-1, 3),
                bgr[:, -8:].reshape(-1, 3),
            ]
        )
        background = np.median(border, axis=0).astype(np.uint8)
        difference = cv2.absdiff(bgr, np.broadcast_to(background, bgr.shape).copy())
        distance = difference.max(axis=2)

        mask = ((distance > BACKGROUND_DELTA).astype(np.uint8)) * 255
        # Cierre amplio: rellena muescas finas del borde (reflejos, sombras)
        # sin borrar un daño real, que es mucho más grande.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

        contour = self._largest_contour(mask)
        if contour is not None:
            ratio = cv2.contourArea(contour) / float(height * width)
            if 0.12 <= ratio <= 0.98:
                return self._refine_roi(gray, contour, distance)

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((9, 9), np.uint8)
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=1)

        full_mask = np.full((height, width), 255, np.uint8)
        contour = self._largest_contour(otsu)
        # Si Otsu tampoco aisló un objeto razonable, se audita el cuadro completo.
        if contour is None or cv2.contourArea(contour) / float(height * width) < 0.12:
            return full_mask, None

        return self._refine_roi(gray, contour, distance)

    def _refine_roi(
        self, gray: np.ndarray, contour: np.ndarray, distance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Máscara extendida y contorno coherente con esa máscara."""
        roi = self._extend_with_damp_edges(gray, contour, distance)
        refined = self._largest_contour(roi)
        return roi, refined if refined is not None else contour

    @staticmethod
    def _extend_with_damp_edges(
        gray: np.ndarray, contour: np.ndarray, distance: np.ndarray
    ) -> np.ndarray:
        """Máscara del palé: silueta + zonas oscuras adyacentes que no son piso."""
        height, width = gray.shape[:2]
        roi = np.zeros((height, width), np.uint8)
        cv2.drawContours(roi, [contour], -1, 255, thickness=cv2.FILLED)

        margin = max(9, int(round(0.02 * min(height, width))))
        near = cv2.dilate(roi, np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8))

        inside = roi > 0
        median = float(np.median(gray[inside])) if np.any(inside) else 128.0
        damp = (gray < 0.80 * median) & (distance > 8) & (near > 0)
        roi[damp] = 255

        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        return roi

    @staticmethod
    def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    @staticmethod
    def _interior_mask(roi_mask: np.ndarray) -> np.ndarray:
        """Interior del palé: el borde de la silueta es un cambio de fondo, no daño."""
        height, width = roi_mask.shape[:2]
        margin = max(5, int(round(0.012 * min(height, width))))
        kernel = np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8)
        return cv2.erode(roi_mask, kernel) > 0

    @staticmethod
    def _ignore_mask(
        shape: tuple[int, ...],
        regions: Sequence[Sequence[int] | Mapping[str, int]] | None,
    ) -> np.ndarray:
        """Máscara de zonas a ignorar (etiquetas y códigos ya identificados)."""
        mask = np.zeros(shape[:2], bool)
        if not regions:
            return mask
        for region in regions:
            box = _normalize_box(region)
            if box is None:
                continue
            x, y, width, height = box
            pad = 8
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1 = min(mask.shape[1], x + width + pad)
            y1 = min(mask.shape[0], y + height + pad)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = True
        return mask

    def _texture_mask(self, gray: np.ndarray) -> np.ndarray:
        """Zonas con alta densidad de bordes: etiquetas, textos y códigos.

        Usa el backend activo: en GPU el gradiente y el filtro de caja se
        calculan como tensores; sólo la umbralización vuelve a NumPy.
        """
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 120)
        edges = self.ops.dilate(edges, 3).astype(np.float32)
        density = self.ops.box_mean(edges, 31)
        return density > (0.30 * 255.0)

    # -- Regiones ---------------------------------------------------------- #
    @staticmethod
    def _blob_ratio(
        mask: np.ndarray, roi_area: float, min_area: float, max_ratio: float
    ) -> tuple[float, np.ndarray, list[int], np.ndarray]:
        """Fracción del área del palé ocupada por manchas de tamaño plausible."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total = 0.0
        kept: list[int] = []
        limit = max_ratio * roi_area
        for index in range(1, count):
            area = float(stats[index, cv2.CC_STAT_AREA])
            if min_area <= area <= limit:
                total += area
                kept.append(index)
        return (total / roi_area if roi_area else 0.0), labels, kept, stats

    @staticmethod
    def _regions_to_contours(
        region_ids: list[int],
        stats: np.ndarray,
        shape: tuple[int, ...],
        limit: int = 8,
    ) -> list[np.ndarray]:
        """Rectángulos (como contornos) de las regiones más grandes.

        Acotado a ``limit`` regiones: sólo se usa para la evidencia visual,
        nunca para el cálculo de la decisión.
        """
        if not region_ids:
            return []
        ordered = sorted(
            region_ids, key=lambda index: float(stats[index, cv2.CC_STAT_AREA]), reverse=True
        )
        mask = np.zeros(shape[:2], np.uint8)
        for index in ordered[:limit]:
            x, y, width, height = (int(value) for value in stats[index, :4])
            cv2.rectangle(mask, (x, y), (x + width, y + height), 255, thickness=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return list(contours)

    # -- Humedad ----------------------------------------------------------- #
    def _moisture_score(
        self, bgr: np.ndarray, area: np.ndarray, textured: np.ndarray
    ) -> tuple[float, dict[str, float], list[tuple[str, np.ndarray, tuple[int, int, int]]]]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        value = hsv[..., 2]
        saturation = hsv[..., 1]

        roi_area = float(np.count_nonzero(area))
        if roi_area == 0:
            return 0.0, {"humidity_ratio": 0.0}, []

        median_value = float(np.median(value[area][::2]))
        dark_cut = max(35, int(median_value * 0.75))
        stain = (value < dark_cut) & area & ~textured & (saturation < 180)
        stain_mask = (stain.astype(np.uint8)) * 255
        stain_mask = cv2.morphologyEx(stain_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        min_stain = max(120.0, 0.0005 * roi_area)
        ratio, _, stain_ids, stain_stats = self._blob_ratio(stain_mask, roi_area, min_stain, 0.5)
        span = max(self.thresholds["moisture_span"], 1e-6)
        score = _clamp01((ratio - self.thresholds["moisture_tolerance"]) / span)

        overlays: list[tuple[str, np.ndarray, tuple[int, int, int]]] = []
        if score >= self.thresholds["finding_min_score"]:
            overlays.extend(
                ("humidity", contour, (0, 140, 255))
                for contour in self._regions_to_contours(stain_ids, stain_stats, stain_mask.shape)
            )

        return score, {"humidity_ratio": ratio}, overlays

    # -- Deformación ------------------------------------------------------- #
    def _deformation_score(self, contour: np.ndarray | None) -> tuple[float, dict[str, float]]:
        if contour is None or len(contour) < 5:
            return 0.0, {"solidity": 1.0, "extent": 1.0}

        contour_area = cv2.contourArea(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = contour_area / hull_area if hull_area > 0 else 0.0

        _, _, width, height = cv2.boundingRect(contour)
        extent = contour_area / float(width * height) if width and height else 0.0

        span = max(self.thresholds["deformation_span"], 1e-6)
        solidity_score = _clamp01((self.thresholds["solidity_floor"] - solidity) / span)
        # El palé llena su caja: menos de 85 % de ocupación ya es anómalo.
        extent_score = _clamp01((0.85 - extent) / 0.20) * 0.8
        return max(solidity_score, extent_score), {"solidity": solidity, "extent": extent}

    # -- Daño superficial -------------------------------------------------- #
    def _surface_damage_score(
        self, gray: np.ndarray, area: np.ndarray, textured: np.ndarray
    ) -> tuple[float, dict[str, float], list[tuple[str, np.ndarray, tuple[int, int, int]]]]:
        roi_area = float(np.count_nonzero(area))
        if roi_area == 0:
            return 0.0, {"surface_anomaly_ratio": 0.0, "crack_ratio": 0.0}, []

        # 1) Micro-anomalías de alta frecuencia (astillas, roturas): en GPU.
        abs_lap = self.ops.laplacian_abs(gray, blur_ksize=5)
        sigma = _noise_sigma(abs_lap[area])
        threshold = max(45.0, float(np.median(abs_lap[area][::2])) + 6.0 * sigma)

        blobs = ((abs_lap > threshold) & area & ~textured).astype(np.uint8) * 255
        blobs = cv2.morphologyEx(blobs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        anomaly_ratio, _, anomaly_regions, anomaly_stats = self._blob_ratio(
            blobs, roi_area, max(24.0, 0.0003 * roi_area), 0.05
        )
        del blobs, abs_lap

        # 2) Grietas: estructuras oscuras, alargadas y estrechas (blackhat): en GPU.
        blackhat = self.ops.blackhat(gray, ksize=21)
        crack_cut = max(
            30.0, float(np.median(blackhat[area][::2])) + 6.0 * _noise_sigma(blackhat[area])
        )
        cracks = ((blackhat > crack_cut) & area & ~textured).astype(np.uint8) * 255
        cracks = cv2.morphologyEx(cracks, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        del blackhat

        min_length = 0.10 * float(min(gray.shape[:2]))
        count, _, crack_stats, _ = cv2.connectedComponentsWithStats(cracks, connectivity=8)
        crack_area = 0.0
        crack_regions: list[int] = []
        for index in range(1, count):
            width = float(crack_stats[index, cv2.CC_STAT_WIDTH])
            height = float(crack_stats[index, cv2.CC_STAT_HEIGHT])
            long_side, short_side = max(width, height), max(1.0, min(width, height))
            if long_side >= min_length and long_side / short_side >= 3.0:
                crack_area += float(crack_stats[index, cv2.CC_STAT_AREA])
                crack_regions.append(index)
        crack_ratio = crack_area / roi_area

        span = max(self.thresholds["damage_span"], 1e-6)
        tolerance = self.thresholds["damage_tolerance"]
        score = max(
            _clamp01((anomaly_ratio - tolerance) / span),
            _clamp01((crack_ratio - tolerance) / (span * 1.5)),
        )

        overlays: list[tuple[str, np.ndarray, tuple[int, int, int]]] = []
        if score >= self.thresholds["finding_min_score"]:
            overlays.extend(
                ("surface_damage", contour, (0, 0, 235))
                for contour in self._regions_to_contours(
                    anomaly_regions, anomaly_stats, gray.shape
                )
            )
            overlays.extend(
                ("crack", contour, (255, 0, 200))
                for contour in self._regions_to_contours(
                    crack_regions, crack_stats, gray.shape
                )
            )

        del cracks
        return (
            score,
            {"surface_anomaly_ratio": anomaly_ratio, "crack_ratio": crack_ratio},
            overlays,
        )

    # -- Calidad de captura ------------------------------------------------ #
    def _capture_quality(self, gray: np.ndarray, area: np.ndarray) -> dict[str, float]:
        response = self.ops.laplacian_abs(gray, blur_ksize=3)
        sharpness = float(response[area].var()) if np.any(area) else float(response.var())
        brightness = float(gray[area].mean()) if np.any(area) else float(gray.mean())
        return {"sharpness": sharpness, "brightness": brightness}

    # -- Inferencia -------------------------------------------------------- #
    def _model_probability(self, bgr: np.ndarray) -> float | None:
        if self._yolo is not None:
            try:
                return self._yolo.probability(bgr)
            except Exception:
                return None

        session = self._session
        if session is None:
            return None
        try:
            spec = session.get_inputs()[0]
            shape = list(spec.shape)
            height = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else 224
            width = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else 224

            resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

            outputs = session.run(None, {spec.name: tensor})
            logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
            if logits.size == 0:
                return None
            if logits.size == 1:
                value = float(logits[0])
                if not 0.0 <= value <= 1.0:
                    value = 1.0 / (1.0 + math.exp(-value))
                return _clamp01(value)
            if np.all(logits >= 0) and abs(float(logits.sum()) - 1.0) < 1e-3:
                probabilities = logits
            else:
                shifted = np.exp(logits - logits.max())
                probabilities = shifted / shifted.sum()
            return _clamp01(float(probabilities[1]))
        except Exception:
            return None

    # -- Agregación y decisión --------------------------------------------- #
    def _combine(self, scores: dict[str, float]) -> float:
        ordered = sorted((_clamp01(value) for value in scores.values()), reverse=True)
        if not ordered:
            return 0.0
        overall = ordered[0]
        for extra in ordered[1:]:
            overall = min(1.0, overall + 0.35 * extra)
        return _clamp01(overall)

    def _grade(self, score: float) -> str:
        if score >= self.thresholds["reject_score"]:
            return "REJECT"
        if score >= self.thresholds["review_score"]:
            return "REVIEW"
        return "OK"

    def _build_findings(self, scores: dict[str, float]) -> list[DefectFinding]:
        labels = {
            "humidity": "Humedad o manchas en el embalaje",
            "deformation": "Deformación estructural del palé",
            "surface_damage": "Grietas o roturas superficiales",
            "cnn": "Anomalía detectada por el modelo cuantizado",
        }
        findings = [
            DefectFinding(
                code=code,
                label=labels.get(code, code),
                score=score,
                severity=_severity(score),
            )
            for code, score in scores.items()
            if score >= self.thresholds["finding_min_score"]
        ]
        findings.sort(key=lambda finding: finding.score, reverse=True)
        return findings
