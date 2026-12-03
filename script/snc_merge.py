# =============================================
# S・C 合算と改善レポート
# =============================================
"""S / C のスコアを重み付き合算し、グラフと改善案を生成する。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# デフォルト重み（フロー上の「分類ラベルの重みを反映」）
DEFAULT_WEIGHTS = {"S": 0.60, "C": 0.40}

DEBUG_PRESETS = [
    {
        "name": "碧志摩メグ",
        "c_text": "志摩市出身の17歳の女の子（身長158cm、体重46kgの設定）。元気いっぱいで前向きな性格。明るく丁寧な話し方で地元の魅力をアピールするトーン。",
    },
    {
        "name": "サイケ・デリーさん",
        "c_text": "ターバンを巻き、大きな舌を出した強烈なルックスが特徴。語尾に「〜デリ」や「ペロ」をつける。少し生意気だがハイテンションで、どこか憎めないトーン。",
    },
    {
        "name": "くまモン",
        "c_text": "やんちゃで好奇心旺盛な男の子。着ぐるみなどの公式活動では「言葉を発しない（しゃべらない）」設定だが、SNSやテキスト上では語尾に「〜だモン」をつけ、フレンドリーかつ無邪気に語りかけるトーン。",
    },
    {
        "name": "ふなっしー",
        "c_text": "両親は普通の梨の木。非常に元気でジャンプ力が高く、「ヒャッハー！」などの奇声が特徴。語尾に「〜なっしー」をつけ、勢いとユーモア重視で自己主張が強いハイテンショントーン。",
    },
    {
        "name": "ねば〜るくん",
        "c_text": "世界中の人々に納豆を好きになってもらうのが夢。喜びや興奮が高まると体が数メートルもびよーんと上に伸びる。語尾に「〜ネバ」をつけ、ポジティブで伸びやかなトーン。",
    },
]


def load_debug_preset(index: int = 0):
    """デバッグ時にフォームへプリセットを流し込み、次のプリセットへ進める。"""
    idx = int(index) % len(DEBUG_PRESETS)
    preset = DEBUG_PRESETS[idx]
    next_index = (idx + 1) % len(DEBUG_PRESETS)
    return (
        None,
        "露出・服装",
        0.4,
        0.5,
        preset.get("c_text", ""),
        0.60,
        0.40,
        None,
        None,
        None,
        None,
        f"Preset: {preset['name']}\nC の入力が埋め込まれました。",
        f"## 総合改善レポート\n\n- **プリセット**: {preset['name']}\n- **用途**: デバッグ用サンプル\n\n### 入力例 (C)\n{preset.get('c_text', '').replace(chr(10), chr(10)+'- ')}",
        next_index,
    )


def merge_scores(
    s: Dict[str, Any],
    c: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    # 総合スコアは廃止。S と C は意味の向きが異なるため、
    # 単一の値にまとめず、個別スコアを独立して扱う。
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    parts = {"S": s, "C": c}
    active = {k: w[k] for k in parts if parts[k].get("ok")}
    if not active:
        return {
            "ok": False,
            "scores": {"S": 0.0, "C": 0.0},
            "weights_used": {},
            "status": "❌ 全ブランチが NG のため合算できません（個別結果を確認してください）",
        }
    z = sum(active.values())
    norm = {k: (active[k] / z) for k in active}
    scores = {
        "S": float(s["score"]) if s.get("ok") else 0.0,
        "C": float(c["score"]) if c.get("ok") else 0.0,
    }
    return {
        "ok": True,
        "scores": scores,
        "weights_used": norm,
        "status": (
            "S と C は独立評価です（総合スコアは廃止）。"
            f"  S={scores['S']:.1%}, C={scores['C']:.1%}"
        ),
    }


def make_merge_chart(scores: Dict[str, float], total: float) -> "Image.Image":
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["S (Sexual)", "C (Character)", "Total"]
    vals = [scores.get("S", 0), scores.get("C", 0), total]
    colors = ["#616161", "#5e35b1", "#f9a825"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("S · C Merge")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return Image.fromarray(buf[:, :, :3])


def build_improvement_report(
    s: Dict[str, Any],
    c: Dict[str, Any],
    merged: Dict[str, Any],
) -> str:
    lines: List[str] = ["## 総合改善レポート", ""]

    # 異常値
    lines.append("### 1. スコア異常値の検知・警告")
    warnings = []
    if s.get("ok") and s["score"] > 0.7:
        warnings.append("- **S**: センシティブ寄りスコアが高いです。画像の露出・表現を確認してください。")
    if c.get("ok"):
        flagged = [item for item in c.get("criteria", []) if item.get("level") != "ok"]
        if c.get("max_risk", 0) >= 70:
            warnings.append(
                f"- **C**: 最大リスク {c.get('max_risk', 0)}%（判定: {c.get('verdict', '—')}）。"
                "キャラクター表現の修正を推奨します。"
            )
        for item in flagged:
            warnings.append(
                f"  - {item.get('label', '観点')}: リスク {item.get('risk', 0)}% — {item.get('reason', '')}"
            )
    if c.get("ok") and c.get("rates"):
        r = c["rates"]
        if r.get("alnum", 0) > 0.5:
            warnings.append("- **C**: 英数字比率が高いです。日本語本文としては偏りがあります。")
        if r.get("kanji", 0) > 0.55:
            warnings.append("- **C**: 漢字比率が高いです。読みやすさの観点からひらがなを増やす余地があります。")
    if not warnings:
        warnings.append("- 特に大きな異常は検出されませんでした。")
    lines.extend(warnings)
    lines.append("")

    # ブランチ別課題
    lines.append("### 2. ブランチ別の課題")
    for name, res in (("S", s), ("C", c)):
        if not res.get("ok"):
            lines.append(f"- **{name}**: NG — {res.get('error', '不明')}")
        else:
            base = f"- **{name}**: OK — score={res['score']:.1%} / {res.get('status', '')}"
            # C ブランチは LLM のカテゴリと講評を追記
            if name == "C" and res.get("category") and res.get("category") not in ("なし", "APIエラー", ""):
                base += f"\n  - **文体カテゴリ**: {res['category']}"
            if name == "C" and res.get("comment"):
                base += f"\n  - **LLM 講評**: {res['comment']}"
            lines.append(base)
    lines.append("")

    # ラベル・重み
    lines.append("### 3. ラベル・重み見直し提案")
    wu = merged.get("weights_used", DEFAULT_WEIGHTS)
    lines.append(f"- 今回使用した正規化重み: S={wu.get('S', 0):.2f}, C={wu.get('C', 0):.2f}")
    lines.append("- 用途に応じて `DEFAULT_WEIGHTS`（snc_merge.py）を調整してください。")
    lines.append("")

    # データ品質
    lines.append("### 4. データ品質フィードバック")
    lines.append("- **S**: 境界事例（水着・軽度露出）の画像を追加すると閾値調整が安定します。")
    lines.append("- **C**: ジャンル別の理想的な文字種比率を目標値として持つと評価が明確になります。")
    lines.append("")

    lines.append("### 5. 独立評価の注意")
    lines.append("- 総合スコアは廃止しました。S（性的・露出表現の懸念）と C（キャラクター表現の適合度）は意味の向きが異なるため、個別に解釈してください。")
    lines.append(merged.get("status", ""))
    return "\n".join(lines)


# ---------- Gradio 向けアダプタ（UI は出力タプルだけ受け取る） ----------
def _missing_branch(name: str) -> dict:
    msg = f"{name} 未配置（{name.lower()}.py がありません）"
    return {
        "ok": False,
        "error": msg,
        "score": 0.0,
        "status": f"❌ {msg}",
        "detail_md": f"**エラー**  \n{msg}",
        "chart_img": None,
        "heat_img": None,
        "attn_score": 0.0,
        "probs": None,
        "rates": {},
        "pr_scores": {},
        "debug_info": "",
    }


def gradio_s(image, heatmap_target, alpha, gamma):
    import branch_s

    r = branch_s.run(image, heatmap_target=heatmap_target, alpha=alpha, gamma=gamma)
    return r["chart_img"], r["heat_img"], r["status"], r["detail_md"]


def gradio_c(text):
    try:
        import branch_c
    except ImportError:
        r = _missing_branch("branch_c")
        return r["chart_img"], r["status"], r["detail_md"], r.get("debug_info", "")
    r = branch_c.run(text)
    return r["chart_img"], r["status"], r["detail_md"], r.get("debug_info", "")


def gradio_all(
    image,
    heatmap_target,
    alpha,
    gamma,
    text_c,
    w_s,
    w_c,
):
    import branch_s

    s = branch_s.run(image, heatmap_target=heatmap_target, alpha=alpha, gamma=gamma)

    try:
        import branch_c
        c = branch_c.run(text_c)
    except ImportError:
        c = _missing_branch("branch_c")

    weights = {"S": float(w_s), "C": float(w_c)}
    merged = merge_scores(s, c, weights=weights)
    chart = None
    report = build_improvement_report(s, c, merged)
    summary = (
        f"S: {s.get('status', '')}\n"
        f"C: {c.get('status', '')}\n"
        f"---\n"
        f"{merged.get('status', '')}"
    )
    return (
        s.get("chart_img"),
        s.get("heat_img"),
        c.get("chart_img"),
        chart,
        summary,
        report,
    )
