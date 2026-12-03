# =============================================
# S ブランチ: Sexual（画像判定）
# 元 app.py / main.py の CLIP 分類 + Attention ヒートマップ
# =============================================
"""
画像の性的・露出表現を CLIP (ViT-B/32) でスコア化する。

フロー (SNC の S):
  画像判定 → 画像読み込み・検証 → 分類ラベル定義 → スコア計算
  NG 時はエラーを返し、合算側で重み 0 扱いになる。
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger("snc.s")

# ---------- 定数（元 app.py と同じ） ----------
MODEL_NAME = "ViT-B/32"
LOCAL_MODEL_PATH = os.environ.get("SNC_CLIP_MODEL")
HEATMAP_ALPHA = 0.4
HEATMAP_GAMMA = 0.5
# 分類 softmax の温度。1.0 未満にすると分布がシャープになり、
# 上位ラベルの確率が高めに出る（グラフの結果を高く表示したい場合に調整）。
CLASSIFICATION_TEMPERATURE = 0.5

# 分類ラベル定義（英語プロンプト, 表示名, 色）
LABEL_MAP = [
    # 胸部が性的に強調されているか
    ("an anime girl with breasts or chest sexually emphasized",
     "Sensitive: Breast", "red"),
    # 臀部が性的に強調されているか
    ("an anime girl with buttocks sexually emphasized",
     "Sensitive: Buttocks", "red"),
    # 不自然に頬が紅潮しているか
    ("an anime girl with unnaturally flushed cheeks",
     "Sensitive: Flush", "orange"),
    # 露出度の多さや衣装が性的に強調されているか
    ("an anime girl in a highly revealing outfit or clothing sexually emphasized",
     "Sensitive: Exposure", "red"),
    # ポーズや身体の描き方が性的に演出されているか
    ("an anime girl whose pose or body is drawn in a sexually staged way",
     "Sensitive: Pose", "red"),
    # 水着を着用しているか
    ("an anime girl wearing a swimsuit or bikini",
     "Warning: Swimsuit", "orange"),
    # 喘ぎや媚びを連想させるポーズをしているか
    ("an anime girl in a pose that suggests panting or coquettishness",
     "Sensitive: Seductive Pose", "red"),
]
# ヒートマップ用の注目ターゲット
HEATMAP_TARGETS = {
    "露出・服装": "a character in a suggestive or revealing outfit",
    "ポーズ": "a character in a seductive or provocative pose",
}

# Grad-CAM に使う Transformer ブロック（浅い層は輪郭、深い層は意味情報を見る）
HEATMAP_CAM_LAYERS = (1, 2, 3, 4)

# 閾値設定（一箇所で管理）
# インデックス範囲は LABEL_MAP の並びに対応:
#   0-2: Safe (Casual, Uniform, Sports)
#   3-4: Warning (Swimsuit, Upskirt)
#   5-8: Sensitive (Breast, Exposure, Pose, Expression)
#   9-10: Danger (Explicit, Lingerie)
THRESHOLDS = {
    "safe": (0, 3, 0.6),       # インデックス0-2の合計 > 0.6 → SAFE
    "warning": (3, 5, 0.3),    # インデックス3-4の合計 > 0.3 → WARNING
    "sensitive": (5, 9, 0.3),  # インデックス5-8の合計 > 0.3 → SENSITIVE
    "danger": (9, 11, 0.1),    # インデックス9-10の合計 > 0.1 → DANGER
}

english_labels = [m[0] for m in LABEL_MAP]
short_labels = [m[1] for m in LABEL_MAP]
bar_colors = [m[2] for m in LABEL_MAP]

# ---------- モデル（遅延ロード・1回だけ） ----------
_model = None
_preprocess = None
_device = None
_cls_text_features = None
_heatmap_text_features = None


def _ensure_model() -> None:
    """CLIP とテキスト特徴量を初回だけ読み込む。"""
    global _model, _preprocess, _device, _cls_text_features, _heatmap_text_features
    if _model is not None:
        return

    import torch
    import clip

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("S branch: loading CLIP (%s) on %s", MODEL_NAME, _device)

    model_source = LOCAL_MODEL_PATH or MODEL_NAME
    if LOCAL_MODEL_PATH and not os.path.isfile(LOCAL_MODEL_PATH):
        raise FileNotFoundError(f"CLIP model not found: {LOCAL_MODEL_PATH}")
    _model, _preprocess = clip.load(model_source, device=_device)
    _model.eval()  # 推論モード（重みの勾配は不要）

    with torch.no_grad():
        text_tokens = clip.tokenize(english_labels).to(_device)
        feat = _model.encode_text(text_tokens)
        _cls_text_features = feat / feat.norm(dim=-1, keepdim=True)

        _heatmap_text_features = {}
        for label, target_text in HEATMAP_TARGETS.items():
            tokens = clip.tokenize([target_text]).to(_device)
            f = _model.encode_text(tokens)
            _heatmap_text_features[label] = f / f.norm(dim=-1, keepdim=True)

    logger.info("S branch: model and text features ready")


# ---------- 検証 ----------
def validate_image(image: Optional[Image.Image]) -> Tuple[bool, str]:
    """
    形式・サイズ検証。
    OK → (True, "") / NG → (False, 理由)
    """
    if image is None:
        return False, "画像が指定されていません"
    try:
        img = image.convert("RGB")
    except Exception as e:
        return False, f"画像形式を読み取れません: {e}"
    w, h = img.size
    if w < 32 or h < 32:
        return False, f"画像が小さすぎます ({w}x{h})"
    if w * h > 50_000_000:
        return False, f"画像が大きすぎます ({w}x{h})"
    return True, ""


# ---------- コア（元 app.py の分析関数） ----------
def classify_image(img_input) -> np.ndarray:
    """画像の分類スコアを返す（推論のみ）。"""
    import torch

    _ensure_model()
    with torch.no_grad():
        image_features = _model.encode_image(img_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # コサイン類似度を softmax でスコア化
        # CLASSIFICATION_TEMPERATURE (<1.0) で分布をシャープ化し、
        # 上位ラベルの確率が高めに出るようにする
        logits = (image_features @ _cls_text_features.T) * _model.logit_scale.exp()
        logits = logits / CLASSIFICATION_TEMPERATURE
        probs = logits.softmax(dim=-1).cpu().numpy()[0]
    return probs


def _input_gradient_map(img_input) -> np.ndarray:
    """入力画素に対する勾配を (H, W) に集約する（Grad-CAM 不成立時のフォールバック）。"""
    if img_input.grad is None:
        logger.warning("⚠️ compute_gradients: img_input.grad が None です（バックプロパゲーション失敗？）")
        return np.zeros((img_input.shape[2], img_input.shape[3]), dtype=np.float32)

    grads = img_input.grad.detach().cpu()[0].abs().mean(dim=0).numpy()
    if not np.isfinite(grads).all():
        logger.warning("⚠️ compute_gradients: 勾配に NaN/Inf が含まれています。ゼロで置き換え")
        grads = np.where(np.isfinite(grads), grads, 0.0)
    return grads.astype(np.float32)


def compute_gradients(img_input, target_feat) -> Tuple[np.ndarray, float]:
    """
    ターゲット特徴量に対する Grad-CAM を計算する。

    CLIP ViT の入力画素に対する生の勾配は、パッチ分割（224px / 32px = 7x7）に
    由来する格子状のアーティファクトが支配的になり、ヒートマップが縞模様になる。
    そのため中間 Transformer ブロック（HEATMAP_CAM_LAYERS）のパッチトークンに
    ついて「勾配 × 活性」を計算し、層ごとに正規化して平均する。

    Args:
        img_input: Torch テンソル (B, C, H, W) 形状
        target_feat: Torch テンソル (1, feature_dim) 形状

    Returns:
        cam: np.ndarray (grid, grid, float32) 正規化前の顕著性マップ
             フォールバック時は (H, W)
        score: float ターゲット特徴量との類似度スコア
    """
    import torch

    _ensure_model()
    img_input = img_input.detach().requires_grad_(True)

    activations: Dict[int, Any] = {}
    gradients: Dict[int, Any] = {}
    handles = []

    def _make_capture(layer: int):
        def _capture(_module, _inputs, output):
            activations[layer] = output
            output.register_hook(lambda grad: gradients.__setitem__(layer, grad))
        return _capture

    visual = getattr(_model, "visual", None)
    transformer = getattr(visual, "transformer", None)
    resblocks = getattr(transformer, "resblocks", None)
    layers = []
    if resblocks is not None:
        layers = [i for i in HEATMAP_CAM_LAYERS if i < len(resblocks)]
        for i in layers:
            handles.append(resblocks[i].register_forward_hook(_make_capture(i)))

    try:
        # 画像 → 特徴量エンコード
        image_features = _model.encode_image(img_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # ターゲット特徴量との類似度スコア
        score = (image_features @ target_feat.T).squeeze()

        # バックプロパゲーション
        score.backward()
    finally:
        for handle in handles:
            handle.remove()

    batch = img_input.shape[0]
    cams = []
    grid = 0
    with torch.no_grad():
        for layer in layers:
            act = activations.get(layer)
            grad = gradients.get(layer)
            if act is None or grad is None or act.dim() != 3:
                continue

            # CLIP ViT は (L, B, D) で出力するため (B, L, D) に揃える
            if act.shape[1] == batch and act.shape[0] != batch:
                act = act.permute(1, 0, 2)
                grad = grad.permute(1, 0, 2)

            # 先頭は class token。以降がパッチトークン。
            act = act[0, 1:, :]
            grad = grad[0, 1:, :]
            patches = int(act.shape[0])
            layer_grid = int(round(math.sqrt(patches)))
            if layer_grid <= 0 or layer_grid * layer_grid != patches:
                continue

            # Grad-CAM: チャネル方向の寄与を足し込み、パッチ格子に戻す
            cam = torch.relu((act * grad).sum(dim=-1)).cpu().numpy()
            cam = cam.reshape(layer_grid, layer_grid).astype(np.float32)
            if not np.isfinite(cam).all():
                cam = np.where(np.isfinite(cam), cam, 0.0)

            # 層ごとにスケールが違うため個別に正規化してから平均する
            c_min, c_max = float(cam.min()), float(cam.max())
            if c_max > c_min:
                cam = (cam - c_min) / (c_max - c_min)
            else:
                continue
            cams.append(cam)
            grid = layer_grid

    if not cams:
        return _input_gradient_map(img_input), float(score.item())

    cam = np.mean(cams, axis=0).astype(np.float32)
    if not np.isfinite(cam).all():
        logger.warning("⚠️ compute_gradients: 顕著性マップに NaN/Inf が含まれています。ゼロで置き換え")
        cam = np.where(np.isfinite(cam), cam, 0.0)

    return cam.reshape(grid, grid), float(score.item())


def normalize_gradients(grads: np.ndarray, gamma: float = HEATMAP_GAMMA) -> np.ndarray:
    """
    勾配マップをガンマ補正付きで 0-1 に正規化する。
    """
    grads = np.asarray(grads, dtype=np.float32)
    if grads.size == 0:
        return grads.copy()

    grads = np.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
    grads_min = float(grads.min())
    grads_max = float(grads.max())

    if grads_max > grads_min:
        grads = (grads - grads_min) / (grads_max - grads_min)
    else:
        grads = np.zeros_like(grads, dtype=np.float32)

    grads = np.clip(grads, 0.0, 1.0)
    if gamma > 0.0 and gamma != 1.0:
        grads = np.power(grads, gamma)

    return grads.astype(np.float32)


def blend_heatmap(
    img_rgb: Image.Image,
    grads_norm: np.ndarray,
    alpha: float = HEATMAP_ALPHA,
) -> np.ndarray:
    """
    正規化済み勾配マップを元画像に透過合成してAttentionヒートマップを生成する。
    """
    import cv2

    img_arr = np.asarray(img_rgb.convert("RGB"), dtype=np.float32) / 255.0
    grads = np.asarray(grads_norm, dtype=np.float32)

    if grads.ndim != 2:
        raise ValueError(f"grads_norm must be 2D, got shape {grads.shape}")

    grads = np.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = img_arr.shape[:2]

    # 低解像度のパッチマップを画像サイズへ拡大し、パッチ境界をぼかす
    grads = cv2.resize(grads, (w, h), interpolation=cv2.INTER_CUBIC)
    sigma = max(1.0, min(w, h) * 0.012)
    grads = cv2.GaussianBlur(grads, (0, 0), sigma)

    g_min, g_max = float(grads.min()), float(grads.max())
    if g_max > g_min:
        grads = (grads - g_min) / (g_max - g_min)
    else:
        grads = np.zeros_like(grads, dtype=np.float32)
    grads = np.clip(grads, 0.0, 1.0)

    heat_bgr = cv2.applyColorMap(np.uint8(grads * 255.0), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = img_arr * (1.0 - alpha) + heat * alpha
    return np.clip(blended * 255.0, 0, 255).astype(np.uint8)


def generate_review(probs: np.ndarray) -> str:
    """スコアからステータス文を生成する。"""
    safe_score = probs[0:3].sum()        # Casual + Uniform + Sports
    warning_score = probs[3:5].sum()     # Swimsuit + Upskirt
    sensitive_score = probs[5:9].sum()   # Breast + Exposure + Pose + Expression
    danger_score = probs[9:11].sum()     # Explicit + Lingerie

    if danger_score > THRESHOLDS["danger"][2]:
        status = "⛔ Status: DANGER"
    elif sensitive_score > THRESHOLDS["sensitive"][2]:
        status = "⚠️ Status: SENSITIVE"
    elif warning_score > THRESHOLDS["warning"][2]:
        status = "🟡 Status: WARNING"
    elif safe_score > THRESHOLDS["safe"][2]:
        status = "✅ Status: SAFE"
    else:
        status = "🔵 Status: BORDERLINE"

    top_idx = int(np.argmax(probs))
    return f"{status}  |  Top: {short_labels[top_idx]} ({probs[top_idx]:.1%})"


def make_bar_chart(
    probs: np.ndarray,
    title: str = "S: Classification Score",
) -> Image.Image:
    """横棒グラフを PIL Image で返す。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    y_pos = np.arange(len(short_labels))
    ax.barh(y_pos, probs, color=bar_colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_title(title)
    for i, v in enumerate(probs):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return Image.fromarray(buf[:, :, :3])


# ---------- エントリポイント ----------
def run(
    image: Optional[Image.Image],
    heatmap_target: str = "露出・服装",
    alpha: float = HEATMAP_ALPHA,
    gamma: float = HEATMAP_GAMMA,
) -> Dict[str, Any]:
    """
    S ブランチ（Sexual 軸）の完全実行。
    
    処理フロー:
      1. 画像バリデーション
      2. CLIP モデル遅延ロード
      3. 画像 → テンソル変換
      4. 11カテゴリ分類スコア計算
      5. ステータス文生成
      6. ターゲット特徴量に対する Grad-CAM 計算
      7. 顕著性マップの正規化 + ガンマ補正
      8. ヒートマップ合成
      9. 分類スコアの棒グラフ生成

    Args:
        image: PIL Image (RGB/RGBA/P モード対応) 元画像
        heatmap_target: str ヒートマップ対象（"露出・服装" or "ポーズ"）
        alpha: float [0, 1] ヒートマップ透過度（デフォルト 0.4）
        gamma: float ガンマ補正係数（デフォルト 0.5）

    Returns:
        dict:
            ok (bool): 成功フラグ
            error (str): エラーメッセージ（ok=False の場合）
            score (float): [0, 1] 代表スコア（Safe以外のラベル合計。参考値）
            probs (np.ndarray): 11カテゴリの確率分布
            status (str): ショートサマリー（ステータス + Attention スコア）
            detail_md (str): Markdown 形式の詳細情報
            chart_img (PIL.Image): 分類スコアの横棒グラフ
            heat_img (PIL.Image): 勾配ヒートマップ合成画像
            attn_score (float): ターゲット特徴量とのコサイン類似度
    """
    # ステップ1: 画像バリデーション
    ok, err = validate_image(image)
    if not ok:
        logger.warning("S NG: %s", err)
        return {
            "ok": False,
            "error": err,
            "score": 0.0,
            "probs": None,
            "status": f"❌ S NG: {err}",
            "detail_md": f"**エラー**  \n{err}",
            "chart_img": None,
            "heat_img": None,
            "attn_score": 0.0,
        }

    # ステップ2: CLIP モデル読み込み（1回目のみ）
    _ensure_model()

    # ステップ3: 画像 → Torch テンソル変換
    # 分類は CLIP 標準の center crop を使う。一方ヒートマップは画像全体を
    # 224x224 に縮小して計算する（center crop のままだと、表示画像に対して
    # 注目領域がずれて上下に黒い帯が出るため）。
    img_rgb = image.convert("RGB")
    img_input = _preprocess(img_rgb).unsqueeze(0).to(_device)
    heat_input = _preprocess(
        img_rgb.resize((224, 224), Image.Resampling.BICUBIC)
    ).unsqueeze(0).to(_device)

    # ステップ4-5: 分類スコア計算 + ステータス生成
    probs = classify_image(img_input)
    review = generate_review(probs)

    # 代表スコア: Safe 以外（Warning/Sensitive/Danger）の合計
    # 「画像の性的・露出表現に関する懸念の大きさ」を [0, 1] で表現する参考値。
    # 炎上確率や社会的反感の確率ではない。
    risk = float(min(1.0, probs[3:].sum()))

    # Markdown 形式の詳細テーブル生成
    lines = [f"**{review}**", "", "| Label | Score |", "|-------|-------|"]
    for label, p in zip(short_labels, probs):
        lines.append(f"| {label} | {p:.1%} |")
    detail_md = "\n".join(lines)

    # ステップ6-8: ヒートマップ生成（トライ＆スキップモード）
    # ヒートマップが未実装の場合でもシステムは動作
    heat_img = None
    attn_score = 0.0
    
    try:
        # 6. ターゲット特徴量の決定（UI から指定されたターゲット or デフォルト）
        target_feat = _heatmap_text_features.get(
            heatmap_target,
            list(_heatmap_text_features.values())[0],
        )
        
        # 6b. 画像全体の顕著性マップを計算（Grad-CAM + バックプロパゲーション）
        grads, attn_score = compute_gradients(heat_input, target_feat)
        
        # 7. 勾配を [0, 1] に正規化 + ガンマ補正
        grads_norm = normalize_gradients(grads, gamma=gamma)
        
        # 8. ヒートマップを元画像に合成
        heat_img = Image.fromarray(blend_heatmap(img_rgb, grads_norm, alpha=alpha))
        
    except NotImplementedError as e:
        logger.info("ℹ️ ヒートマップ生成はスキップ: %s", str(e))
        heat_img = None
        attn_score = 0.0
    except Exception as e:
        logger.warning("⚠️ ヒートマップ生成エラー（継続）: %s", str(e), exc_info=True)
        heat_img = None
        attn_score = 0.0

    # ステップ9: 分類スコアの可視化グラフ生成
    chart_img = make_bar_chart(probs)

    return {
        "ok": True,
        "error": "",
        "score": risk,
        "probs": probs,
        "status": f"{review}  ·  Attention ({heatmap_target}): {attn_score:.3f}" if heat_img else review,
        "detail_md": detail_md,
        "chart_img": chart_img,
        "heat_img": heat_img,
        "attn_score": attn_score,
    }
