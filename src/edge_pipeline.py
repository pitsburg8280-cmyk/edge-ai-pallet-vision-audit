"""Script principal: captura, auditoría y exportación.

Une los dos módulos del sistema en un único pipeline de borde:

    captura (imagen/video/cámara) -> lectura de códigos -> auditoría de
    integridad -> decisión (RELEASE / REVIEW / REJECT) -> JSON + CSV

Hardware: el dispositivo se elige en un solo punto (``src.device``) e imprime
al arrancar. Con GPU NVIDIA el cómputo pesado corre en CUDA; sin GPU el
pipeline sigue operando sobre CPU con OpenCV.

Uso típico::

    python -m src.edge_pipeline --source data/sample_images
    python src/edge_pipeline.py --source 0 --max-frames 50 --save-annotated
    python -m src.edge_pipeline --device cuda --batch-size 8
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.barcode_reader import BarcodeResult, annotate as annotate_codes, read_barcodes
from src.defect_detector import IntegrityReport, PalletDefectDetector
from src.device import (
    DEFAULT_MAX_WIDTH,
    DEVICE_CHOICES,
    configure_torch,
    device_info,
    release_memory,
    resolve_device,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"}

DEFAULT_SOURCE = PROJECT_ROOT / "data" / "sample_images"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "output_logs"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "quantized" / "pallet_defect.onnx"
DEFAULT_BATCH_SIZE = 8

CSV_FIELDS = [
    "audit_id",
    "timestamp",
    "source",
    "frame_index",
    "decision",
    "integrity_score",
    "integrity_grade",
    "codes_found",
    "valid_codes",
    "codes",
    "top_defect",
    "sharpness",
    "latency_ms",
    "device",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _decide(codes: list[BarcodeResult], integrity: IntegrityReport) -> tuple[str, list[str]]:
    """Aplica las reglas de negocio del muelle."""
    reasons: list[str] = []
    valid_codes = [code for code in codes if code.checksum_valid is not False]

    if not codes:
        reasons.append("sin código legible en la unidad logística")
    elif not valid_codes:
        reasons.append("ningún código supera la validación de contenido")

    if integrity.grade == "REJECT":
        reasons.append("daño de integridad alto")
        return "REJECT", reasons
    if integrity.grade == "REVIEW":
        reasons.append("integridad en zona de revisión")
        return "REVIEW", reasons
    if reasons:
        return "REVIEW", reasons
    return "RELEASE", reasons


def _identification_block(codes: list[BarcodeResult]) -> dict[str, Any]:
    valid = sum(1 for code in codes if code.checksum_valid is not False)
    if not codes:
        status = "no_code"
    elif valid == 0:
        status = "invalid"
    else:
        status = "validated"
    return {
        "status": status,
        "codes_found": len(codes),
        "valid_codes": valid,
        "codes": [code.to_dict() for code in codes],
    }


class PalletVisionAudit:
    """Orquestador del pipeline de auditoría."""

    def __init__(
        self,
        output_dir: str | Path = DEFAULT_OUTPUT,
        model_path: str | Path | None = DEFAULT_MODEL,
        detector: PalletDefectDetector | None = None,
        *,
        save_annotated: bool = False,
        validate_codes: bool = True,
        verbose: bool = True,
        device: str = "auto",
        max_width: int = DEFAULT_MAX_WIDTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.annotated_dir = self.output_dir / "annotated"
        self.max_width = max_width
        self.batch_size = max(1, batch_size)
        self.verbose = verbose
        self.save_annotated = save_annotated
        self.validate_codes = validate_codes

        # Selección centralizada de hardware (una sola vez por proceso).
        self.device = resolve_device(device)
        configure_torch()
        self.hardware = device_info(self.device)
        self.detector = detector or PalletDefectDetector(
            model_path, device=self.device, max_width=max_width
        )

    @property
    def device_kind(self) -> str:
        return getattr(self.device, "type", "cpu") if self.device is not None else "cpu"

    def log_hardware(self) -> None:
        if self.verbose:
            print(f"[hardware] dispositivo: {self.hardware.describe()}", flush=True)
            print(f"[hardware] motor de integridad: {self.detector.engine}", flush=True)

    # -- Auditoría de un cuadro ------------------------------------------- #
    def audit_frame(
        self, frame: np.ndarray, source_label: str, frame_index: int = 0
    ) -> dict[str, Any]:
        started = time.perf_counter()
        codes = read_barcodes(
            frame, validate=self.validate_codes, max_width=self.max_width, device=self.device
        )
        # Las etiquetas ya identificadas no son daño del palé.
        label_regions = [code.bbox for code in codes if code.bbox]
        integrity = self.detector.analyze(frame, ignore_regions=label_regions)
        latency_ms = (time.perf_counter() - started) * 1000.0

        decision, reasons = _decide(codes, integrity)
        height, width = frame.shape[:2]
        record = {
            "audit_id": uuid.uuid4().hex[:12],
            "timestamp": _utc_now(),
            "source": source_label,
            "frame_index": frame_index,
            "decision": decision,
            "reasons": reasons,
            "identification": _identification_block(codes),
            "integrity": integrity.to_dict(),
            "quality": {
                "sharpness": round(integrity.metrics.get("sharpness", 0.0), 2),
                "brightness": round(integrity.metrics.get("brightness", 0.0), 2),
                "warning": self._quality_warning(integrity.metrics),
            },
            "image": {"width": width, "height": height},
            "latency_ms": round(latency_ms, 2),
            "device": self.device_kind,
        }

        if self.save_annotated:
            self._save_annotated(frame, codes, integrity, record["audit_id"])

        return record

    @staticmethod
    def _quality_warning(metrics: dict[str, float]) -> str | None:
        if metrics.get("sharpness", 999.0) < 45.0:
            return "low_sharpness"
        brightness = metrics.get("brightness", 128.0)
        if brightness < 45.0:
            return "underexposed"
        if brightness > 225.0:
            return "overexposed"
        return None

    def _save_annotated(
        self,
        frame: np.ndarray,
        codes: list[BarcodeResult],
        integrity: IntegrityReport,
        audit_id: str,
    ) -> None:
        self.annotated_dir.mkdir(parents=True, exist_ok=True)
        canvas = self.detector.annotate(frame, integrity)
        canvas = annotate_codes(canvas, codes)
        cv2.imwrite(str(self.annotated_dir / f"{audit_id}.jpg"), canvas)

    # -- Recorrido de fuentes --------------------------------------------- #
    def run(
        self,
        source: str | Path | int,
        *,
        every_n: int = 1,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        kind, target, label = resolve_source(source)
        self.log_hardware()
        if self.verbose:
            print(f"Fuente: {label} ({kind}) | lote: {self.batch_size} cuadros")

        records: list[dict[str, Any]] = []
        for position, (frame_index, frame, frame_label) in enumerate(
            self._iter_frames(kind, target, label, every_n, max_frames), start=1
        ):
            record = self.audit_frame(frame, frame_label, frame_index)
            records.append(record)
            if self.verbose:
                print(_format_line(record))

            # Cierre de lote: se suelta el cuadro y se vacía la caché de CUDA,
            # para que la RAM/VRAM no crezca entre tandas.
            del frame
            if position % self.batch_size == 0:
                release_memory(collect=True)

        release_memory(collect=True)
        summary = self._summarize(records, label)
        if records:
            files = self.export(records, summary)
            summary["output_files"] = {name: str(path) for name, path in files.items()}
        if self.verbose:
            _print_summary(summary)
        return {"summary": summary, "records": records}

    def _iter_frames(
        self,
        kind: str,
        target: Any,
        label: str,
        every_n: int,
        max_frames: int | None,
    ) -> Iterator[tuple[int, np.ndarray, str]]:
        if kind == "images":
            emitted = 0
            for index, path in enumerate(target):
                frame = cv2.imread(str(path))
                if frame is None:
                    print(f"[aviso] no se pudo leer la imagen: {path}", file=sys.stderr)
                    continue
                yield index, frame, str(path)
                emitted += 1
                if max_frames and emitted >= max_frames:
                    return
            return

        capture = cv2.VideoCapture(str(target) if kind == "video" else int(target))
        if not capture.isOpened():
            raise RuntimeError(f"no se pudo abrir la fuente de video: {label}")
        stride = max(1, every_n)
        emitted = 0
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % stride == 0:
                    yield index, frame, f"{label}#{index}"
                    emitted += 1
                    if max_frames and emitted >= max_frames:
                        break
                index += 1
        finally:
            capture.release()

    # -- Exportación ------------------------------------------------------- #
    def _summarize(self, records: list[dict[str, Any]], label: str) -> dict[str, Any]:
        decisions = {"RELEASE": 0, "REVIEW": 0, "REJECT": 0}
        for record in records:
            decisions[record["decision"]] = decisions.get(record["decision"], 0) + 1

        scores = [record["integrity"]["score"] for record in records]
        latencies = [record["latency_ms"] for record in records]
        codes_read = sum(record["identification"]["codes_found"] for record in records)
        codes_valid = sum(record["identification"]["valid_codes"] for record in records)
        without_code = sum(1 for record in records if record["identification"]["status"] == "no_code")

        return {
            "source": label,
            "generated_at": _utc_now(),
            "engine": self.detector.engine,
            "device": self.device_kind,
            "hardware": self.hardware.describe(),
            "frames_audited": len(records),
            "decisions": decisions,
            "codes": {
                "read": codes_read,
                "validated": codes_valid,
                "frames_without_code": without_code,
            },
            "integrity": {
                "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
                "max_score": round(max(scores), 4) if scores else 0.0,
            },
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        }

    def export(self, records: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self.output_dir / f"audit_{stamp}.json"
        csv_path = self.output_dir / f"audit_{stamp}.csv"

        report = {
            "report_id": uuid.uuid4().hex,
            "generated_at": _utc_now(),
            "engine": self.detector.engine,
            "device": self.device_kind,
            "hardware": self.hardware.describe(),
            "summary": summary,
            "records": records,
        }
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerow(_flatten(record))

        return {"json": json_path, "csv": csv_path}


def _flatten(record: dict[str, Any]) -> dict[str, Any]:
    findings = record["integrity"]["findings"]
    return {
        "audit_id": record["audit_id"],
        "timestamp": record["timestamp"],
        "source": record["source"],
        "frame_index": record["frame_index"],
        "decision": record["decision"],
        "integrity_score": record["integrity"]["score"],
        "integrity_grade": record["integrity"]["grade"],
        "codes_found": record["identification"]["codes_found"],
        "valid_codes": record["identification"]["valid_codes"],
        "codes": ";".join(code["value"] for code in record["identification"]["codes"]),
        "top_defect": findings[0]["code"] if findings else "",
        "sharpness": record["quality"]["sharpness"],
        "latency_ms": record["latency_ms"],
        "device": record.get("device", "cpu"),
    }


def _format_line(record: dict[str, Any]) -> str:
    identification = record["identification"]
    name = Path(record["source"]).name or record["source"]
    return (
        f"[{record['frame_index']:04d}] {name:<28} -> {record['decision']:<7} "
        f"integridad={record['integrity']['score']:.2f} "
        f"códigos={identification['valid_codes']}/{identification['codes_found']} "
        f"({record['latency_ms']:.1f} ms)"
    )


def _print_summary(summary: dict[str, Any]) -> None:
    decisions = summary["decisions"]
    print("\n--- Resumen de auditoría ---")
    if "device" in summary:
        print(f"Dispositivo              : {summary['device']} ({summary.get('hardware', '')})")
    print(f"Cuadros auditados : {summary['frames_audited']}")
    print(f"Release / Review / Reject: {decisions.get('RELEASE', 0)} / {decisions.get('REVIEW', 0)} / {decisions.get('REJECT', 0)}")
    print(f"Códigos leídos / válidos : {summary['codes']['read']} / {summary['codes']['validated']}")
    print(f"Integridad media / máx.  : {summary['integrity']['avg_score']:.2f} / {summary['integrity']['max_score']:.2f}")
    print(f"Latencia media           : {summary['avg_latency_ms']:.1f} ms")
    for name, path in summary.get("output_files", {}).items():
        print(f"Salida {name:<9}: {path}")


def resolve_source(raw: str | Path | int) -> tuple[str, Any, str]:
    """Resuelve una fuente de entrada a ``(tipo, destino, etiqueta)``."""
    if isinstance(raw, int):
        return "camera", raw, f"camera:{raw}"

    text = str(raw).strip()
    if text.isdigit():
        return "camera", int(text), f"camera:{text}"

    path = Path(text).expanduser()
    if not path.exists():
        candidate = PROJECT_ROOT / text
        if candidate.exists():
            path = candidate

    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise FileNotFoundError(f"no se encontraron imágenes en {path}")
        return "images", images, path.name

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            return "video", path, path.name
        if suffix in IMAGE_EXTENSIONS:
            return "images", [path], path.name
        raise ValueError(f"extensión no soportada: {suffix}")

    raise FileNotFoundError(f"la fuente no existe: {raw}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Edge AI Pallet Vision & Shrinkage Audit: auditoría de códigos e integridad de palés.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="Carpeta, imagen, video o índice de cámara (p. ej. 0).",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Carpeta de logs JSON/CSV.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Modelo opcional (.pt YOLO en GPU u .onnx) para la etapa de integridad.",
    )
    parser.add_argument("--no-model", action="store_true", help="Ignora el modelo y usa sólo heurísticas.")
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="Hardware: auto (CUDA si existe), cuda (obligatorio) o cpu.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=DEFAULT_MAX_WIDTH,
        help="Ancho máximo (px) al que se reduce cada cuadro antes de procesar.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Cuadros por lote; al cerrar cada lote se libera RAM/VRAM.",
    )
    parser.add_argument("--every-n", type=int, default=1, help="Procesar 1 de cada N cuadros en video.")
    parser.add_argument("--max-frames", type=int, default=None, help="Límite de cuadros a auditar.")
    parser.add_argument("--save-annotated", action="store_true", help="Guardar imágenes con la evidencia visual.")
    parser.add_argument("--no-code-validation", action="store_true", help="Desactiva la validación de dígitos de control.")
    parser.add_argument("--quiet", action="store_true", help="Suprime el progreso por consola.")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)

    try:
        pipeline = PalletVisionAudit(
            output_dir=args.output,
            model_path=None if args.no_model else args.model,
            save_annotated=args.save_annotated,
            validate_codes=not args.no_code_validation,
            verbose=not args.quiet,
            device=args.device,
            max_width=args.max_width,
            batch_size=args.batch_size,
        )
    except RuntimeError as error:
        print(f"[error] {error}", file=sys.stderr)
        return 2

    try:
        pipeline.run(args.source, every_n=args.every_n, max_frames=args.max_frames)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"[error] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
