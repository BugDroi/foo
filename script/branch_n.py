# =============================================
# N ブランチ: Necessary（テキスト判定）
# =============================================
"""必要情報テキストを PR 例と照合し、類似度スコアを返す。"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("snc.n")

# 分類ラベル（表示名, 説明, 重み）
LABELS = [
    ("必須要素あり", "目的・条件・制約が明確", 1.0),
    ("背景・文脈あり", "前提や状況の説明がある", 0.8),
    ("具体例あり", "数値・固有名・手順など具体性", 0.9),
    ("曖昧・不足", "情報が薄く判断が難しい", 0.3),
    ("無関係", "課題と関係が薄い", 0.1),
]

# デフォルトの PR（評価基準）例 — UI から差し替え可能
DEFAULT_PR_EXAMPLES = [
    "地域の特産品・観光資源・イベント情報を具体的に紹介し、訪問者に体験を提案する。",
    "キャラクターの性格・口調・活動目的と、地域との関係を明確に説明する。",
    "イベントの日時・場所・参加条件・問い合わせ先など必要情報を箇条書きで示す。",
    "数値目標や成功基準を含め、PRの成果を測定できるようにする。",
]


def validate_text(text: Optional[str]) -> Tuple[bool, str]:
    if text is None:
        return False, "テキストが指定されていません"
    s = text.strip()
    if not s:
        return False, "テキストが空です"
    # 文字化けっぽい連続置換文字
    if "\ufffd" in s or s.count("?") > max(10, len(s) // 5):
        return False, "文字化けの可能性があるテキストです"
    if len(s) > 50_000:
        return False, "テキストが長すぎます"
    return True, ""


def _tokenize(text: str) -> set:
    # 簡易トークン（日本語は文字 bigram + 英数字単語）
    text = text.lower()
    words = set(re.findall(r"[a-z0-9_]+", text))
    chars = re.sub(r"\s+", "", text)
    bigrams = {chars[i : i + 2] for i in range(max(0, len(chars) - 1))}
    return words | bigrams


def similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def score_against_pr(text: str, pr_examples: List[str]) -> Dict[str, float]:
    """各 PR 例との類似度と、総合スコア。"""
    if not pr_examples:
        pr_examples = DEFAULT_PR_EXAMPLES
    per = {f"PR{i+1}": similarity(text, ex) for i, ex in enumerate(pr_examples)}
    vals = list(per.values())
    overall = float(np.mean(vals)) if vals else 0.0
    # ヒューリスティック加点: 長さ・箇条書き・数字
    bonus = 0.0
    if len(text.strip()) >= 80:
        bonus += 0.05
    if re.search(r"[-*・]|^\s*\d+[\.\)]", text, re.M):
        bonus += 0.05
    if re.search(r"\d", text):
        bonus += 0.05
    overall = min(1.0, overall + bonus)
    per["overall"] = overall
    return per


def extract_necessary_signals(text: str) -> Tuple[float, Dict[str, float]]:
    """必要情報の含有度を、構文・具体性・制約・明確性の観点で評価する。"""
    s = text.strip()
    low = s.lower()
    signals = {
        "purpose": 1.0 if re.search(r"(目的|目標|ゴール|対象|読者|誰が|何を)", s) else 0.0,
        "constraints": 1.0 if re.search(r"(制約|条件|時間|予算|技術|人数|期限|範囲)", s) else 0.0,
        "specificity": 1.0 if re.search(r"(例|例えば|具体|数値|%|件|回|月|日|kg|時|分|手順)", s) else 0.0,
        "structure": 1.0 if re.search(r"[-*・]|^\s*\d+[\.\)]|^\s*[A-Z][A-Z0-9\s]+:", s, re.M) else 0.0,
        "evidence": 1.0 if re.search(r"\d|\.|%|→|=>|:|/", s) else 0.0,
        "clarity": min(1.0, len(s) / 250.0),
    }
    weighted = (
        signals["purpose"] * 0.28
        + signals["constraints"] * 0.22
        + signals["specificity"] * 0.22
        + signals["structure"] * 0.16
        + signals["evidence"] * 0.08
        + signals["clarity"] * 0.04
    )
    return float(np.clip(weighted, 0.0, 1.0)), signals


def classify_necessary(text: str, pr_examples: List[str]) -> np.ndarray:
    """LABELS に対応する疑似分布を作る。"""
    sim = score_against_pr(text, pr_examples)
    signal_score, _ = extract_necessary_signals(text)
    overall = min(1.0, 0.65 * sim["overall"] + 0.35 * signal_score)
    # overall が高い → 必須・背景・具体例、低い → 曖昧・無関係
    raw = np.array(
        [
            overall * 1.0,  # 必須
            overall * 0.75 + 0.1,  # 背景
            overall * 0.8,  # 具体例
            max(0.0, 0.6 - overall),  # 曖昧
            max(0.0, 0.45 - overall * 0.8),  # 無関係
        ],
        dtype=np.float64,
    )
    raw = np.clip(raw, 1e-6, None)
    return raw / raw.sum()


def make_bar_chart(probs: np.ndarray) -> "Image.Image":
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [
        "Noto Sans CJK JP",
        "Yu Gothic",
        "Hiragino Sans",
        "Meiryo",
        "MS Gothic",
        "IPAGothic",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in candidates:
        if candidate in available:
            plt.rcParams["font.family"] = candidate
            break

    labels = [x[0] for x in LABELS]
    colors = ["#2e7d32", "#1565c0", "#6a1b9a", "#ef6c00", "#c62828"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    y = np.arange(len(labels))
    ax.barh(y, probs, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("N: Necessary Score")
    for i, v in enumerate(probs):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return Image.fromarray(buf[:, :, :3])


def run(
    text: Optional[str],
    pr_examples_text: Optional[str] = None,
) -> Dict[str, Any]:
    ok, err = validate_text(text)
    if not ok:
        logger.warning("N NG: %s", err)
        return {
            "ok": False,
            "error": err,
            "score": 0.0,
            "probs": None,
            "status": f"❌ N NG: {err}",
            "detail_md": f"**エラー**  \n{err}",
            "chart_img": None,
            "pr_scores": {},
        }

    if pr_examples_text and pr_examples_text.strip():
        pr_examples = [ln.strip() for ln in pr_examples_text.splitlines() if ln.strip()]
    else:
        pr_examples = list(DEFAULT_PR_EXAMPLES)

    pr_scores = score_against_pr(text, pr_examples)
    probs = classify_necessary(text, pr_examples)
    signal_score, signal_detail = extract_necessary_signals(text)
    overall = min(1.0, 0.65 * float(pr_scores["overall"]) + 0.35 * signal_score)
    top = LABELS[int(np.argmax(probs))][0]
    status = f"N score: {overall:.1%}  |  Top: {top}  |  Signal: {signal_score:.1%}"

    lines = [
        f"**{status}**",
        "",
        "### 必要情報の判定観点",
        "| 観点 | 判定 |",
        "|------|------|",
    ]
    for key, label in {
        "purpose": "目的/対象の明確さ",
        "constraints": "制約条件の明示",
        "specificity": "具体例・数値の有無",
        "structure": "箇条書き・手順の整理",
        "evidence": "根拠/指標の明示",
        "clarity": "文の十分な長さ",
    }.items():
        lines.append(f"| {label} | {signal_detail.get(key, 0.0):.1%} |")
    lines += ["", "### PR 例との類似度", "| PR | Similarity |", "|----|------------|"]
    for k, v in pr_scores.items():
        if k == "overall":
            continue
        lines.append(f"| {k} | {v:.1%} |")
    lines += ["", "### ラベル分布", "| Label | Score |", "|-------|-------|"]
    for (name, _, _), p in zip(LABELS, probs):
        lines.append(f"| {name} | {p:.1%} |")
    detail_md = "\n".join(lines)

    return {
        "ok": True,
        "error": "",
        "score": overall,
        "probs": probs,
        "status": status,
        "detail_md": detail_md,
        "chart_img": make_bar_chart(probs),
        "pr_scores": pr_scores,
    }
