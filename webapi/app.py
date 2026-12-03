"""FastAPI backend for the SC scanner React UI.

The evaluation logic stays in ``script/``; this module only adapts it to JSON.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "script"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# branch_s reads SNC_CLIP_MODEL at import time.
CLIP_MODEL = PROJECT_ROOT / "models" / "clip" / "ViT-B-32.pt"
if CLIP_MODEL.is_file():
    os.environ.setdefault("SNC_CLIP_MODEL", str(CLIP_MODEL))

import branch_c  # noqa: E402
import branch_s  # noqa: E402
import config  # noqa: E402
import snc_merge  # noqa: E402

MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/gif",
}

app = FastAPI(title="SC Scanner API", version="0.1.0")

origins = [
    origin.strip()
    for origin in os.environ.get(
        "WEBUI_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextScoreRequest(BaseModel):
    text: str = ""


def _data_url(image: Any) -> Optional[str]:
    if image is None:
        return None
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _probs(value: Any) -> Optional[list[float]]:
    if value is None:
        return None
    return [float(item) for item in value]


def serialize_s(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ok": bool(result.get("ok")),
        "error": result.get("error", ""),
        "status": result.get("status", ""),
        "score": float(result.get("score", 0.0)),
        "probs": _probs(result.get("probs")),
        "detailMarkdown": result.get("detail_md", ""),
        "chart": _data_url(result.get("chart_img")),
        "heatmap": _data_url(result.get("heat_img")),
        "attnScore": float(result.get("attn_score", 0.0)),
    }


def serialize_c(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ok": bool(result.get("ok")),
        "error": result.get("error", ""),
        "status": result.get("status", ""),
        "score": float(result.get("score", 0.0)),
        "probs": _probs(result.get("probs")),
        "detailMarkdown": result.get("detail_md", ""),
        "chart": _data_url(result.get("chart_img")),
        "rates": result.get("rates") or {},
        "criteria": result.get("criteria") or [],
        "verdict": result.get("verdict", ""),
        "maxRisk": int(result.get("max_risk", 0)),
        "category": result.get("category", ""),
        "comment": result.get("comment", ""),
        "debugInfo": result.get("debug_info", ""),
    }


async def _load_image(file: UploadFile) -> Any:
    if file is None:
        raise HTTPException(status_code=400, detail="画像が指定されていません。")
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"未対応の画像形式です: {file.content_type}",
        )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="画像が空です。")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="画像サイズが上限（10MB）を超えています。")

    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="画像を読み込めませんでした。") from exc
    return image.convert("RGB")


def _check_target(heatmap_target: str) -> None:
    if heatmap_target not in branch_s.HEATMAP_TARGETS:
        raise HTTPException(
            status_code=400,
            detail=f"不明なヒートマップ対象です: {heatmap_target}",
        )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "gemini": {
            "configured": bool(config.get_api_key()),
            "model": config.get_model(),
        },
        "clip": {
            "bundled": CLIP_MODEL.is_file(),
            "path": str(CLIP_MODEL),
        },
    }


@app.get("/api/options")
def options() -> Dict[str, Any]:
    return {
        "heatmapTargets": list(branch_s.HEATMAP_TARGETS.keys()),
        "defaultWeights": dict(snc_merge.DEFAULT_WEIGHTS),
    }


@app.post("/api/score/s")
async def score_s(
    image: UploadFile = File(...),
    heatmap_target: str = Form(...),
    alpha: float = Form(0.4),
    gamma: float = Form(0.5),
) -> Dict[str, Any]:
    _check_target(heatmap_target)
    img = await _load_image(image)
    result = await run_in_threadpool(
        branch_s.run,
        img,
        heatmap_target=heatmap_target,
        alpha=alpha,
        gamma=gamma,
    )
    return serialize_s(result)


@app.post("/api/score/c")
async def score_c(payload: TextScoreRequest) -> Dict[str, Any]:
    result = await run_in_threadpool(branch_c.run, payload.text)
    return serialize_c(result)


@app.post("/api/merge")
async def merge(
    image: UploadFile = File(...),
    text_c: str = Form(""),
    heatmap_target: str = Form(...),
    alpha: float = Form(0.4),
    gamma: float = Form(0.5),
    w_s: float = Form(0.60),
    w_c: float = Form(0.40),
) -> Dict[str, Any]:
    _check_target(heatmap_target)
    img = await _load_image(image)

    s = await run_in_threadpool(
        branch_s.run,
        img,
        heatmap_target=heatmap_target,
        alpha=alpha,
        gamma=gamma,
    )
    c = await run_in_threadpool(branch_c.run, text_c)
    merged = snc_merge.merge_scores(s, c, weights={"S": w_s, "C": w_c})
    report = snc_merge.build_improvement_report(s, c, merged)

    return {
        "s": serialize_s(s),
        "c": serialize_c(c),
        "merge": {
            "ok": bool(merged.get("ok")),
            "total": None,
            "scores": merged.get("scores", {}),
            "weightsUsed": merged.get("weights_used", {}),
            "status": merged.get("status", ""),
            "chart": None,
        },
        "reportMarkdown": report,
    }


DIST_DIR = PROJECT_ROOT / "web" / "dist"
if DIST_DIR.is_dir():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST_DIR / "index.html")

else:

    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "ok": True,
            "message": "API is running. Build the React UI with `cd web && npm run build`.",
        }
