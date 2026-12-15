"""Stateless web demo. Decode one upload once, then compare two local CNNs."""
import json
from io import BytesIO
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

if __package__:
    from .model import TrashClassifier
    from .scratch import NAMES, OUT
else:
    from model import TrashClassifier
    from scratch import NAMES, OUT

app = FastAPI(title="Phân loại rác qua ảnh")
classifier = TrashClassifier()
second = TrashClassifier(next(name for name in NAMES if name != classifier.architecture))
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 30_000_000


def infer(model, image):
    started = perf_counter()
    label, score, title = model.predict(image)
    return {"architecture": model.architecture, "prediction": label, "confidence": score,
            "label_vi": title, "inference_ms": round(1000 * (perf_counter() - started), 2),
            "low_confidence": score < .60,
            "high_confidence": model.threshold is not None and score >= model.threshold}


@app.post("/predict")
def predict_image(image: UploadFile = File(...)):
    payload = image.file.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        return JSONResponse({"error": "Ảnh vượt quá 12 MiB."}, status_code=413)
    try:
        with Image.open(BytesIO(payload), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > MAX_PIXELS:
                return JSONResponse({"error": "Ảnh vượt quá 30 megapixel."}, status_code=413)
            rgb = ImageOps.exif_transpose(source).convert("RGB")
    except Image.DecompressionBombError:
        return JSONResponse({"error": "Ảnh vượt quá 30 megapixel."}, status_code=413)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return JSONResponse({"error": "Không đọc được ảnh. Hãy chọn JPG, PNG hoặc WebP."}, status_code=400)
    primary = infer(classifier, rgb)
    alternate = infer(second, rgb)
    return {"success": True, **primary, "models": [primary, alternate],
            "agreement": primary["prediction"] == alternate["prediction"]}


@app.get("/api/comparison")
def comparison():
    reports = []
    for model in (classifier, second):
        report = json.loads((OUT / f"{model.architecture}.json").read_text(encoding="utf-8"))
        macro = report["test_report"]["macro avg"]
        reports.append({"architecture": model.architecture, "accuracy": report["test_accuracy"],
                        "precision": macro["precision"], "recall": macro["recall"],
                        "f1": macro["f1-score"], "parameters": report["parameters"],
                        "validation_f1": report.get("validation", {}).get("macro_f1", report["validation_macro_f1"])})
    return {"models": reports, "samples": int(macro["support"])}


@app.get("/reports/{filename}")
def chart(filename: str):
    if filename not in {"comparison.png", "curves.png", "balance.png", "confusion.png", "comparison.csv"}:
        return JSONResponse({"error": "Không tìm thấy báo cáo."}, status_code=404)
    return FileResponse(OUT / filename)


app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "web_classifier",
                           html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
