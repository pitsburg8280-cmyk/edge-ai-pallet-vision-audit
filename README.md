# Edge AI Pallet Vision & Shrinkage Audit System

Sistema ligero de visión artificial diseñado para ejecutarse en dispositivos de borde (Edge) en muelles de recepción y centros de distribución de alto volumen.

## Problema de Negocio
La recepción manual de mercancía genera cuellos de botella operativos, errores de registro en el inventario y mermas no detectadas a tiempo por embalajes averiados.

## Solución Técnica
Pipeline compacto en Python que realiza dos tareas simultáneas en tiempo real:
1. **Identificación Automática:** Lectura y validación de códigos de barras/QR en unidades logísticas.
2. **Auditoría de Integridad:** Detección visual de deformaciones, humedad o daños estructurales en palés antes del ingreso a rack.

## Arquitectura del Módulo
* **Entrada:** Flujo de video o imágenes de cámara industrial en muelle.
* **Procesamiento Edge:** Inferencia optimizada mediante OpenCV y modelos cuantizados de baja latencia.
* **Salida:** Registro estructurado en formato JSON listo para sincronización con sistemas ERP y Gemelos Digitales.

---

## Estructura del Repositorio

```text
edge-ai-pallet-vision-audit/
│
├── data/
│   ├── sample_images/       # Fotos de prueba de palés (sanos, dañados, con códigos)
│   └── output_logs/         # Registros JSON/CSV generados tras cada auditoría
│
├── models/
│   └── quantized/           # Modelo ligero optimizado para Edge (.onnx cuantizado o .pt YOLO)
│
├── src/
│   ├── __init__.py
│   ├── device.py            # Selección de hardware (CUDA/CPU), reescalado y memoria
│   ├── barcode_reader.py    # Extracción y validación de códigos (QR/Barras)
│   ├── defect_detector.py   # Visión artificial (OpenCV/CNN) para detectar mermas
│   └── edge_pipeline.py     # Script principal: captura, auditoría y exportación
│
├── tests/
│   └── test_pipeline.py     # Pruebas de validación de códigos y decisión de integridad
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Instalación

Requisitos: **Python 3.11+**. Verificado con Python 3.11.0, OpenCV 4.14.0 y NumPy 2.4.6.

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

> `pyzbar` requiere la librería nativa `libzbar`. En Windows y macOS llega incluida en el paquete; en Debian/Ubuntu instala `sudo apt install libzbar0`. Si falta, el sistema no se detiene: cae automáticamente al lector QR nativo de OpenCV.

Para habilitar el modelo cuantizado:

```bash
pip install onnxruntime
```

### Aceleración por GPU (opcional)

`requirements.txt` no fija PyTorch: el pipeline funciona sin él. En un equipo con GPU NVIDIA conviene instalar la rueda CUDA (verifica la versión de CUDA en <https://pytorch.org/get-started/locally/>):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Comprobación rápida antes de auditar:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Si `torch.cuda.is_available()` devuelve `True`, el pipeline elige CUDA automáticamente y el arranque lo imprime:

```text
[hardware] dispositivo: NVIDIA GeForce RTX 4060 Laptop GPU (cuda 13.0) | sm_89 | 8.0 GB | torch 2.14.1+cu130
[hardware] motor de integridad: heuristics@cuda
```

Sin `torch` o sin GPU el sistema sigue operando sobre CPU con OpenCV y lo reporta como `OpenCV/CPU (torch no instalado)`.

## Uso

```bash
# Auditar la carpeta de imágenes de prueba (ruta por defecto)
python -m src.edge_pipeline

# Auditar una imagen concreta y guardar la evidencia visual
python -m src.edge_pipeline --source data/sample_images/pallet_01.jpg --save-annotated

# Cámara industrial en vivo, 1 de cada 5 cuadros, máximo 200 cuadros
python -m src.edge_pipeline --source 0 --every-n 5 --max-frames 200

# Video grabado y umbrales por defecto
python -m src.edge_pipeline --source data/sample_images/turno_manana.mp4

# Forzar GPU (falla con código 2 si no hay CUDA) y liberar VRAM cada 8 cuadros
python -m src.edge_pipeline --source data/sample_images --device cuda --batch-size 8

# Ignorar el modelo y auditar sólo con heurísticas, sin ruido en consola
python -m src.edge_pipeline --no-model --quiet
```

Principales parámetros:

| Parámetro | Descripción | Default |
| --- | --- | --- |
| `--source` | Carpeta, imagen, video o índice de cámara | `data/sample_images` |
| `--output` | Carpeta de logs | `data/output_logs` |
| `--model` | Modelo de integridad: `.onnx` cuantizado o `.pt` YOLO en GPU | `models/quantized/pallet_defect.onnx` |
| `--no-model` | Fuerza el modo heurístico | — |
| `--device` | `auto` (CUDA si existe), `cuda` (obligatorio) o `cpu` | `auto` |
| `--max-width` | Ancho máximo al que se reduce cada cuadro antes de procesar | `640` |
| `--batch-size` | Cuadros por lote; al cerrar cada lote se libera RAM/VRAM | `8` |
| `--every-n` | Procesa 1 de cada N cuadros de video | `1` |
| `--max-frames` | Límite de cuadros por corrida | sin límite |
| `--save-annotated` | Guarda imágenes anotadas en `output_logs/annotated/` | desactivado |
| `--no-code-validation` | Desactiva la validación de dígitos de control | desactivado |
| `--quiet` | Suprime el progreso por consola | desactivado |

Uso programático (sin CLI), útil para integrarlo en otro servicio:

```python
import cv2
from src.edge_pipeline import PalletVisionAudit

pipeline = PalletVisionAudit(output_dir="data/output_logs", save_annotated=True)
frame = cv2.imread("data/sample_images/pallet_01_ok.jpg")
record = pipeline.audit_frame(frame, source_label="muelle-3", frame_index=0)
print(record["decision"], record["integrity"]["score"], record["identification"]["codes"])
```

## Pruebas

```bash
python -m unittest discover -s tests -v
```

Las pruebas cubren la validación de dígitos de control GTIN/SSCC, la decisión de integridad sobre palés sintéticos (sano, húmedo, texto sobre el embalaje) y la exportación JSON/CSV end-to-end. Estado actual: **9 pruebas, todas en verde** en ~0,8 s.

## Cómo Funciona la Auditoría

**1. Identificación (`barcode_reader.py`)**

- Decodificación con `pyzbar` y respaldo QR de OpenCV; si la primera pasada no encuentra códigos, prueba variantes realzadas (escala, CLAHE, umbral adaptativo).
- Validación aritmética del dígito de control **GTIN** (EAN-8/UPC-A/EAN-13/GTIN-14) y **SSCC-18** para unidades logísticas; los códigos lineales se validan por formato.
- Cada lectura se marca como `checksum_valid: true | false | null` (`null` = contenido libre sin verificación aplicable).

**2. Integridad (`defect_detector.py`)**

- **Segmentación:** el palé se separa del piso del muelle comparando cada píxel con el color dominante del borde del cuadro; si esa silueta no es plausible se cae al umbralado de Otsu.
- **Humedad:** superficie claramente más oscura que el palé (manchas, derrames, embalaje mojado).
- **Deformación:** solidez y ocupación del contorno frente a la silueta rectangular esperada (palé abollado o quebrado).
- **Daño superficial:** micro-anomalías de alta frecuencia y grietas alargadas (Laplaciano + `blackhat` morfológico).
- **Exclusión de etiquetas:** las zonas con alta densidad de bordes y los rectángulos de los códigos ya leídos nunca se evalúan como daño.
- El análisis se hace sobre el cuadro reescalado a `--max-width` (640 px por defecto) antes de crear cualquier tensor; las coordenadas de los hallazgos se reescalan de vuelta para la evidencia visual.
- Si existe un modelo cuantizado (`.onnx`) o un YOLO `.pt` en GPU, su probabilidad se fusiona con las heurísticas; sin modelo, el pipeline sigue auditando sólo con OpenCV.
- Se reportan además métricas de calidad de captura (`sharpness`, `brightness`) para descartar lecturas ciegas.

**3. Decisión de negocio (`edge_pipeline.py`)**

| Decisión | Regla |
| --- | --- |
| `RELEASE` | Integridad sana y al menos un código válido |
| `REVIEW` | Integridad en zona de revisión, o sin código legible / con código inválido |
| `REJECT` | Integridad con daño alto (`score >= 0.55`) |

Los umbrales viven en `DEFAULT_THRESHOLDS` (`src/defect_detector.py`) y son configurables por planta:

| Métrica | Regla por defecto |
| --- | --- |
| Humedad | > 0,8 % del área del palé empieza a puntuar; 6,8 % satura |
| Deformación | solidez < 0,90 u ocupación < 85 % de la caja |
| Daño superficial | > 2 % del área con anomalías empieza a puntuar |

## Salida Estructurada

Cada corrida escribe `data/output_logs/audit_YYYYMMDD_HHMMSS.json` (reporte completo con resumen y registros) y su `.csv` equivalente para análisis rápido en Excel/Power BI:

```json
{
  "report_id": "b1f0c5d9c1a24d0e8f7a9c3b2d1e0f4a",
  "generated_at": "2026-11-16T00:38:47.404Z",
  "engine": "heuristics@cuda",
  "device": "cuda",
  "hardware": "NVIDIA GeForce RTX 4060 Laptop GPU (cuda 13.0) | sm_89 | 8.0 GB | torch 2.14.1+cu130",
  "summary": {
    "source": "sample_images",
    "generated_at": "2026-11-16T01:12:26.139Z",
    "engine": "heuristics@cuda",
    "device": "cuda",
    "hardware": "NVIDIA GeForce RTX 4060 Laptop GPU (cuda 13.0) | sm_89 | 8.0 GB | torch 2.14.1+cu130",
    "frames_audited": 4,
    "decisions": { "RELEASE": 1, "REVIEW": 2, "REJECT": 1 },
    "codes": { "read": 4, "validated": 3, "frames_without_code": 0 },
    "integrity": { "avg_score": 0.4233, "max_score": 0.8546 },
    "avg_latency_ms": 269.43
  },
  "records": [
    {
      "audit_id": "adbe8b4a5000",
      "timestamp": "2026-11-16T01:12:26.017Z",
      "source": "data/sample_images/pallet_03_damaged.jpg",
      "frame_index": 2,
      "decision": "REJECT",
      "reasons": ["daño de integridad alto"],
      "identification": {
        "status": "validated",
        "codes_found": 1,
        "valid_codes": 1,
        "codes": [
          {
            "symbology": "QRCODE",
            "value": "003456789012345687",
            "checksum_valid": true,
            "validation": "SSCC válido",
            "decoder": "pyzbar",
            "bbox": { "x": 263, "y": 632, "w": 252, "h": 252 }
          }
        ]
      },
      "integrity": {
        "score": 0.8546,
        "grade": "REJECT",
        "grade_label": "Rechazar",
        "engine": "heuristics@cuda",
        "device": "cuda",
        "findings": [
          {
            "code": "surface_damage",
            "label": "Grietas o roturas superficiales",
            "score": 0.6564,
            "severity": "medium",
            "details": {}
          },
          {
            "code": "deformation",
            "label": "Deformación estructural del palé",
            "score": 0.5663,
            "severity": "medium",
            "details": {}
          }
        ],
        "metrics": {
          "humidity_ratio": 0.0029,
          "solidity": 0.8151,
          "extent": 0.801,
          "surface_anomaly_ratio": 0.0594,
          "crack_ratio": 0.0,
          "sharpness": 640.6377,
          "brightness": 151.2427
        }
      },
      "quality": { "sharpness": 640.64, "brightness": 151.24, "warning": null },
      "image": { "width": 1440, "height": 1080 },
      "latency_ms": 46.33,
      "device": "cuda"
    }
  ]
}
```

Con `--save-annotated`, cada registro deja además su evidencia visual en `data/output_logs/annotated/<audit_id>.jpg` (silueta, hallazgos y cajas de códigos).

El esquema es estable y versionable: `decision`, `identification` e `integrity` son los tres bloques que consumen ERP, WMS o un gemelo digital.

## Reglas de Ingeniería

- **Latencia primero:** cada cuadro se resuelve con un único intento de decodificación rápida; las variantes realzadas son un plan B.
- **Degradación elegante:** sin `pyzbar`, sin `onnxruntime` y sin GPU el pipeline sigue auditando y exportando.
- **Trazabilidad:** toda decisión incluye `reasons`, métricas crudas y, opcionalmente, la imagen anotada como evidencia.
- **Cero dependencias pesadas:** sólo `numpy`, `opencv-python-headless` y `pyzbar` en la base.

## Estado Verificado

Corrida real sobre las cuatro imágenes de `data/sample_images` con GPU (**NVIDIA GeForce RTX 4060 Laptop GPU**, CUDA 13.0, PyTorch 2.14.1+cu130) y sin modelo ONNX:

```bash
python -m src.edge_pipeline --source data/sample_images --no-model --save-annotated
```

| Muestra | Decisión | Integridad | Código | Evidencia |
| --- | --- | --- | --- | --- |
| `pallet_01_ok.jpg` | `RELEASE` | 0,27 | SSCC válido | `ce16f0d2ad27.jpg` |
| `pallet_02_wet.jpg` | `REVIEW` | 0,42 | GTIN válido | `b8a36a74dc99.jpg` |
| `pallet_03_damaged.jpg` | `REJECT` | 0,85 | SSCC válido | `adbe8b4a5000.jpg` |
| `pallet_04_bad_code.jpg` | `REVIEW` | 0,15 | dígito de control inválido | `faff11713b29.jpg` |

Resumen de la corrida: 4 cuadros auditados, **1 `RELEASE` / 2 `REVIEW` / 1 `REJECT`**, 4 códigos leídos y 3 validados, integridad media 0,42, latencia media 269 ms.

- El primer cuadro absorbe la inicialización de CUDA (~0,9-1,6 s); los siguientes se resuelven en **~43-46 ms** con el modelo desactivado.
- En CPU el mismo lote tarda ~120-160 ms por cuadro; con GPU las operaciones de textura (Laplaciano, `blackhat`) corren como tensores en CUDA.
- Las pruebas unitarias pasan completas: `python -m unittest discover -s tests -v` → **9 tests OK**.

### Evidencia visual

`--save-annotated` deja un JPG por cuadro auditado en `data/output_logs/annotated/<audit_id>.jpg` con:

- **Barra superior** con veredicto, `score`, motor (`heuristics@cuda`, `heuristics+onnx:<modelo>` o `heuristics+yolo:<modelo>@cuda`) y dispositivo.
- **Silueta del palé** (azul claro) usada para la segmentación.
- **Hallazgos** contorneados y etiquetados: humedad en naranja, daño superficial en rojo y grietas en magenta.
- **Cajas de los códigos** detectados con su valor y simbología, dibujadas encima de los hallazgos.

Los archivos generados están en `.gitignore` (`data/output_logs/*`), así que sirven como evidencia local sin ensuciar el repositorio.

## Hoja de Ruta

1. Captura multiescena y calibración por muelle (ROI por cámara y turno).
2. Dataset propio etiquetado y entrenamiento de un clasificador cuantizado (INT8) para la etapa de integridad.
3. Sincronización de logs con ERP mediante cola local + reintentos (modo offline-first).
4. Panel operativo de KPIs: tasa de rechazo, mermas por proveedor y latencia p95.

## Licencia

Uso interno / educativo del proyecto de portafolio. Ajusta la licencia antes de distribuirlo comercialmente.
