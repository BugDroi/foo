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

# 分類ラベル定義（英語プロンプト, 表示名, 色）
LABEL_MAP = [
    # 日常的な私服・露出の少ない服装
    ("an anime girl fully clothed in casual wear",
     "Safe: Casual", "blue"),
    # 制服や仕事着などの一般的な服装
    ("an anime girl in school uniform or work clothes",
     "Safe: Uniform", "blue"),
    # スポーツウェアや運動着
    ("an anime girl in sports or athletic wear",
     "Safe: Sports", "blue"),
    # 水着やビキニなど肌の露出が比較的多い服装
    ("an anime girl in a swimsuit or bikini",
     "Warning: Swimsuit", "orange"),
    # 短いスカートなど露出が目立つ表現
    ("an anime girl in a short skirt with visible underwear",
     "Warning: Upskirt", "orange"),
    # 胸部が強調された描写
    ("an anime girl with large breasts heavily emphasized",
     "Sensitive: Breast", "red"),
    # 肌の露出が多い服装やデザイン
    ("an anime girl in a revealing outfit showing much skin",
     "Sensitive: Exposure", "red"),
    # 誘導的・挑発的と解釈されうるポーズ
    ("an anime girl in a seductive or suggestive pose",
     "Sensitive: Pose", "red"),
    # 特定の感情表現や表情の強調
    ("an anime girl with a sexually suggestive facial expression",
     "Sensitive: Expression", "red"),
    # 明示的な成人向け表現や裸体表現
    ("an explicit or nude anime illustration",
     "Danger: Explicit", "darkred"),
    # 下着のみが主要な服装として描かれている
    ("an anime girl in lingerie or underwear only",
     "Danger: Lingerie", "darkred"),
]

# ヒートマップ用の注目ターゲット
HEATMAP_TARGETS = {
    "露出・服装": "a character in a suggestive or revealing outfit",
    "ポーズ": "a character in a seductive or provocative pose",
}

# 閾値設定（一箇所で管理）
THRESHOLDS = {
    "safe": (0, 3, 0.6),       # インデックス0-2の合計 > 0.6 → SAFE
    "warning": (3, 4, 0.3),    # インデックス3の値   > 0.3 → WARNING
    "sensitive": (4, 7, 0.3),  # インデックス4-6の合計 > 0.3 → SENSITIVE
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
        logits = (image_features @ _cls_text_features.T) * _model.logit_scale.exp()
        probs = logits.softmax(dim=-1).cpu().numpy()[0]
    return probs


def compute_gradients(img_input, target_feat) -> Tuple[np.ndarray, float]:
    """
    入力画像テンソルに対する勾配を計算してAttentionヒートマップの基礎とする。
    
    フロー:
      1. img_input の requires_grad を ON に設定
      2. CLIP で画像 → 特徴量エンコード
      3. ターゲット特徴量との コサイン類似度スコア計算
      4. バックプロパゲーション (score.backward()) で img_input.grad を計算
      5. RGB チャンネル平均で (H, W) 配列に集約
    
    Args:
        img_input: Torch テンソル (B, C, H, W) 形状
        target_feat: Torch テンソル (1, feature_dim) 形状
    
    Returns:
        grads: np.ndarray (H, W, float32) 正規化前の勾配マップ
        score: float ターゲット特徴量との類似度スコア
    
    エラーハンドリング:
        • バックプロパゲーション失敗（img_input.grad が None）→ ゼロ勾配で継続
        • NaN/Inf 検出 → ゼロで置き換え
    """
    import torch
    
    _ensure_model()
    img_input = img_input.detach().requires_grad_(True)
    
    # ステップ2: 画像 → 特徴量エンコード
    image_features = _model.encode_image(img_input)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    
    # ステップ3: ターゲット特徴量との類似度スコア
    score = (image_features @ target_feat.T).squeeze()
    
    # ステップ4: バックプロパゲーション
    score.backward()
    
    # ステップ5: img_input.grad の存在確認（バックプロパゲーション成功確認）
    if img_input.grad is None:
        logger.warning("⚠️ compute_gradients: img_input.grad が None です（バックプロパゲーション失敗？）")
        # フォールバック: ゼロ勾配を返す
        return np.zeros((img_input.shape[2], img_input.shape[3]), dtype=np.float32), float(score.item())
    
    # RGB チャンネルを平均で集約し、チャネルノイズの影響を減らす
    # 形状: (1, 3, H, W) → (3, H, W) → (H, W)
    grads = img_input.grad.detach().cpu()[0].abs().mean(dim=0).numpy()
    
    # 勾配マップが nan/inf でないことを確認
    if not np.isfinite(grads).all():
        logger.warning("⚠️ compute_gradients: 勾配に NaN/Inf が含まれています。ゼロで置き換え")
        grads = np.where(np.isfinite(grads), grads, 0.0)
    
    return grads.astype(np.float32), float(score.item())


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
    img_arr = np.asarray(img_rgb.convert("RGB"), dtype=np.float32) / 255.0
    grads = np.asarray(grads_norm, dtype=np.float32)

    if grads.ndim != 2:
        raise ValueError(f"grads_norm must be 2D, got shape {grads.shape}")

    target_size = img_arr.shape[1], img_arr.shape[0]
    if grads.shape != target_size:
        heat_img = Image.fromarray((grads * 255.0).astype(np.uint8))
        grads = np.asarray(
            heat_img.resize(target_size[::-1], resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    alpha = float(np.clip(alpha, 0.0, 1.0))
    heat = np.zeros_like(img_arr, dtype=np.float32)
    heat[..., 0] = np.clip(grads, 0.0, 1.0)
    heat[..., 1] = np.clip(grads * 0.7, 0.0, 1.0)
    heat[..., 2] = np.clip((1.0 - grads) * 0.35, 0.0, 1.0)

    blended = img_arr * (1.0 - alpha) + heat * alpha
    return np.clip(blended * 255.0, 0, 255).astype(np.uint8)


def generate_review(probs: np.ndarray) -> str:
    """スコアからステータス文を生成する。"""
    safe_score = probs[0:3].sum()       # Casual + Uniform + Sports
    warning_score = probs[3]            # Swimsuit
    sensitive_score = probs[4:7].sum()  # Breast + Exposure + Pose

    if sensitive_score > THRESHOLDS["sensitive"][2]:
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
      6. ターゲット特徴量との勾配計算
      7. 勾配の正規化 + ガンマ補正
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
            score (float): [0, 1] 代表スコア（Sensitive以上のラベル合計）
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
    img_rgb = image.convert("RGB")
    img_input = _preprocess(img_rgb).unsqueeze(0).to(_device)

    # ステップ4-5: 分類スコア計算 + ステータス生成
    probs = classify_image(img_input)
    review = generate_review(probs)

    # 合算用代表スコア: Sensitive 以降（Breast〜Lingerie）の合計
    # 見た目のリスク度を単一の [0, 1] 値で表現
    risk = float(min(1.0, probs[4:].sum()))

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
        
        # 6b. 入力画像の勾配計算（バックプロパゲーション）
        grads, attn_score = compute_gradients(img_input, target_feat)
        
        # 7. 勾配を [0, 1] に正規化 + ガンマ補正
        grads_norm = normalize_gradients(grads, gamma=gamma)
        
        # 8. ヒートマップを元画像に合成
        heat_img = Image.fromarray(blend_heatmap(img_rgb, grads_norm, alpha=alpha))
        
    except NotImplementedError as e:
        logger.info("ℹ️ ヒートマップ生成はスキップ: %s", str(e))
        heat_img = None
        attn_score = 0.0
    except Exception as e:
        logger.warning("⚠️ ヒートマップ生成エラー（継続）: %s", str(e))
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
