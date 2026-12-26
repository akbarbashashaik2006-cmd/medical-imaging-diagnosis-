"""Robust loading of uploaded chest X-rays (DICOM, PNG, JPG) + metadata and input checks."""
from __future__ import annotations

import io
import re

import numpy as np
import pydicom
from PIL import Image
try:
    from pydicom.pixels import apply_modality_lut, apply_voi_lut
except ImportError:  # pydicom < 3
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
    if hi - lo < 1e-6:
        lo, hi = float(arr.min()), float(arr.max()) + 1e-6
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def _parse_age(value) -> int | None:
    if value is None or value == "":
        return None
    m = re.match(r"^\s*(\d+)\s*([YMWD]?)", str(value).upper())
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2) or "Y"
    years = {"Y": n, "M": n // 12, "W": n // 52, "D": n // 365}[unit]
    return years if 0 <= years <= 120 else None


def _norm_sex(v) -> str | None:
    v = str(v or "").strip().upper()
    return {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}.get(v)


def _norm_view(v) -> str | None:
    v = str(v or "").strip().upper()
    return v if v in ("AP", "PA") else None


def read_dicom(data: bytes):
    """Return (gray uint8 HxW, meta dict, header dict)."""
    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    if not getattr(ds, "file_meta", None) or "TransferSyntaxUID" not in ds.file_meta:
        ds.file_meta = getattr(ds, "file_meta", pydicom.dataset.FileMetaDataset())
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
    arr = ds.pixel_array
    if arr.ndim == 3:  # multi-frame or RGB — take first frame / convert
        arr = arr[0] if arr.shape[-1] not in (3, 4) else arr[..., :3].mean(-1)
    try:
        arr = apply_modality_lut(arr, ds)
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass
    gray = _to_uint8(arr)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        gray = 255 - gray
    meta = {
        "age": _parse_age(getattr(ds, "PatientAge", None)),
        "sex": _norm_sex(getattr(ds, "PatientSex", None)),
        "view": _norm_view(getattr(ds, "ViewPosition", None)),
    }
    header = {
        "patient_id": str(getattr(ds, "PatientID", "") or ""),
        "modality": str(getattr(ds, "Modality", "") or ""),
        "body_part": str(getattr(ds, "BodyPartExamined", "") or ""),
        "description": str(getattr(ds, "SeriesDescription", "") or getattr(ds, "StudyDescription", "") or ""),
        "rows": int(gray.shape[0]),
        "cols": int(gray.shape[1]),
    }
    return gray, meta, header


def load_upload(data: bytes, filename: str = ""):
    """Load any supported upload. Returns (gray uint8, meta, header, source, warnings)."""
    warnings: list[str] = []
    name = filename.lower()
    is_dicom = name.endswith(".dcm") or data[128:132] == b"DICM"
    if is_dicom:
        gray, meta, header = read_dicom(data)
        source = "dicom"
        if header["modality"] and header["modality"].upper() not in ("CR", "DX", "DR"):
            warnings.append(f"DICOM modality is '{header['modality']}', not a plain radiograph (CR/DX).")
        bp = header["body_part"].upper()
        if bp and "CHEST" not in bp and "THORAX" not in bp and "LUNG" not in bp:
            warnings.append(f"DICOM body part is '{header['body_part']}', not CHEST.")
    else:
        img = Image.open(io.BytesIO(data))
        rgb = np.asarray(img.convert("RGB")).astype(np.float32)
        # colourfulness check — X-rays are grayscale
        sat = float(np.mean(np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])))
        if sat > 12:
            warnings.append("Image contains colour; chest radiographs are grayscale. It may not be an X-ray.")
        gray = _to_uint8(np.asarray(img.convert("L")))  # same intensity normalisation as DICOM path
        meta ={"age": None, "sex": None, "view": None}
        header = {"patient_id": "", "modality": "", "body_part": "", "description": "",
                  "rows": int(gray.shape[0]), "cols": int(gray.shape[1]), "colourfulness": round(sat, 1)}
        source = "image"
    h, w = gray.shape
    if min(h, w) < 224:
        warnings.append(f"Low resolution ({w}x{h}); at least 512x512 is recommended.")
    if max(h, w) / max(1, min(h, w)) > 1.6:
        warnings.append(f"Unusual aspect ratio ({w}x{h}); frontal chest films are roughly square.")
    if gray.std() < 15:
        warnings.append("Very low contrast image.")
    return gray, meta, header, source, warnings


def meta_vector(meta: dict) -> np.ndarray:
    """[age/100, age_known, sex_M, sex_F, view_AP, view_PA] — zeros mean 'unknown'."""
    age = meta.get("age")
    try:
        age = None if age in (None, "", "Unknown") or (isinstance(age, float) and np.isnan(age)) else float(age)
    except (TypeError, ValueError):
        age = None
    sex = _norm_sex(meta.get("sex"))
    view = _norm_view(meta.get("view"))
    return np.array([
        (age or 0.0) / 100.0, 1.0 if age is not None else 0.0,
        1.0 if sex == "M" else 0.0, 1.0 if sex == "F" else 0.0,
        1.0 if view == "AP" else 0.0, 1.0 if view == "PA" else 0.0,
    ], dtype=np.float32)
