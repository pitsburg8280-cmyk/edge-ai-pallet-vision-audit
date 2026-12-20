"""Pruebas enfocadas del pipeline de auditoría.

Cubren las tres piezas con comportamiento propio: validación de códigos,
decisión de integridad sobre un palé sintético y exportación del registro.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.barcode_reader import gtin_check_digit, validate_code, validate_gtin, validate_sscc
from src.defect_detector import PalletDefectDetector
from src.edge_pipeline import PalletVisionAudit

FLOOR = (70, 70, 70)
WOOD = (112, 143, 168)


def make_pallet(wet: bool = False, qr_text: str | None = None) -> np.ndarray:
    image = np.full((540, 720, 3), FLOOR, np.uint8)
    cv2.rectangle(image, (80, 120), (640, 460), WOOD, -1)
    if wet:
        cv2.ellipse(image, (360, 290), (150, 90), 0, 0, 360, (30, 40, 52), -1)
        image = cv2.GaussianBlur(image, (31, 31), 0)
    if qr_text:
        qr = cv2.QRCodeEncoder_create().encode(qr_text)
        qr = cv2.resize(qr, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        qr = cv2.copyMakeBorder(qr, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        y, x = 150, 420
        image[y : y + qr.shape[0], x : x + qr.shape[1]] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    return image


class ChecksumTests(unittest.TestCase):
    def test_check_digit_matches_known_gs1_values(self) -> None:
        self.assertEqual(gtin_check_digit("750123456789"), 3)
        self.assertEqual(gtin_check_digit("00345678901234567"), 0)

    def test_gtin_and_sscc_validation(self) -> None:
        self.assertEqual(validate_gtin("7501234567893"), (True, "GTIN válido"))
        self.assertFalse(validate_gtin("7501234567890")[0])
        self.assertTrue(validate_sscc("003456789012345670")[0])
        self.assertFalse(validate_sscc("003456789012345671")[0])

    def test_free_text_qr_has_no_checksum(self) -> None:
        valid, message = validate_code("QRCODE", "PAL-2026-0002")
        self.assertIsNone(valid)
        self.assertIn("contenido libre", message)


class IntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = PalletDefectDetector(use_model=False)

    def test_healthy_pallet_is_released(self) -> None:
        report = self.detector.analyze(make_pallet())
        self.assertEqual(report.grade, "OK", report.to_dict())

    def test_wet_pallet_reports_humidity(self) -> None:
        report = self.detector.analyze(make_pallet(wet=True))
        self.assertIn("humidity", [finding.code for finding in report.findings])
        self.assertNotEqual(report.grade, "OK")

    def test_ignore_regions_do_not_create_findings(self) -> None:
        image = make_pallet()
        baseline = self.detector.analyze(image)
        noisy = image.copy()
        cv2.putText(noisy, "LOTE 2026", (110, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        noisy_report = self.detector.analyze(noisy, ignore_regions=[(100, 130, 220, 50)])
        self.assertLessEqual(noisy_report.score - baseline.score, 0.1)

    def test_empty_image_is_rejected_as_input(self) -> None:
        with self.assertRaises(ValueError):
            self.detector.analyze(np.zeros((0, 0, 3), np.uint8))


class PipelineTests(unittest.TestCase):
    def test_audit_frame_decodes_code_and_exports(self) -> None:
        sscc = "003456789012345670"
        frame = make_pallet(qr_text=sscc)

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = PalletVisionAudit(
                output_dir=tmp, detector=PalletDefectDetector(use_model=False), verbose=False
            )
            record = pipeline.audit_frame(frame, "unit-test.jpg", 0)

            self.assertEqual(record["decision"], "RELEASE", record)
            identification = record["identification"]
            self.assertEqual(identification["codes_found"], 1)
            self.assertEqual(identification["codes"][0]["value"], sscc)
            self.assertTrue(identification["codes"][0]["checksum_valid"])

            files = pipeline.export([record], pipeline._summarize([record], "unit-test"))
            report = json.loads(Path(files["json"]).read_text(encoding="utf-8"))
            self.assertEqual(report["records"][0]["decision"], "RELEASE")
            csv_lines = Path(files["csv"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(csv_lines), 2)

    def test_invalid_code_goes_to_review(self) -> None:
        frame = make_pallet(qr_text="003456789012345671")
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = PalletVisionAudit(
                output_dir=tmp, detector=PalletDefectDetector(use_model=False), verbose=False
            )
            record = pipeline.audit_frame(frame, "unit-test.jpg", 0)
        self.assertEqual(record["decision"], "REVIEW", record)
        self.assertFalse(record["identification"]["codes"][0]["checksum_valid"])


if __name__ == "__main__":
    unittest.main()
