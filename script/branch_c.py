# =============================================
# C ブランチ: Character（テキスト判定） - Gemini API 版
# =============================================
"""キャラクター・物語表現の観点別リスクを Gemini API で評価する。"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import get_model, make_client

logger = logging.getLogger("snc.c")

# 観点2「キャラや物語などに問題があるか否か (Character)」の評価項目。
# risk は 0（問題なし）〜100（明確な問題）で、スコアは「問題なし = 高い」に変換する。
CRITERIA: List[Dict[str, str]] = [
    {
        "key": "sexual_innuendo",
        "label": "性的なほのめかし",
        "chart_label": "Sexual\ninnuendo",
        "question": "キャラクター設定やセリフに性的なほのめかしがないか",
    },
    {
        "key": "unnecessary_info",
        "label": "PRに不必要な情報",
        "chart_label": "Unnecessary\ninfo",
        "question": "PRキャラクターとして不必要な情報が含まれていないか",
    },
    {
        "key": "female_supporting_role",
        "label": "女性の補助的役割",
        "chart_label": "Supporting\nrole",
        "question": "女性が男性を補助する役割として描かれていないか",
    },
    {
        "key": "gender_stereotypes",
        "label": "固定的な性別イメージ",
        "chart_label": "Gender\nstereotypes",
        "question": "女性らしさ・男性らしさなどの固定的なイメージを強調していないか",
    },
    {
        "key": "gender_norms",
        "label": "ジェンダー規範の再生産",
        "chart_label": "Gender\nnorms",
        "question": "女性に対するジェンダー規範を再生産していないか",
    },
]

RISK_REVIEW = 40
RISK_ISSUE = 70


def validate_text(text: Optional[str]) -> Tuple[bool, str]:
    if text is None:
        return False, "テキストが指定されていません"
    s = text.strip()
    if not s:
        return False, "テキストが空です"
    if "\ufffd" in s:
        return False, "文字化けの可能性があるテキストです"
    if len(s) > 50_000:
        return False, "テキストが長すぎます"
    return True, ""


def char_type_ratios(text: str) -> Dict[str, float]:
    """各文字種の割合 (0-1)。空白除外。参考指標として残す。"""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return {"kanji": 0, "hiragana": 0, "katakana": 0, "alnum": 0, "other": 0}
    n = len(chars)

    def ratio(pred):
        return sum(1 for c in chars if pred(c)) / n

    return {
        "kanji": ratio(lambda c: "\u4e00" <= c <= "\u9fff"),
        "hiragana": ratio(lambda c: "\u3040" <= c <= "\u309f"),
        "katakana": ratio(lambda c: "\u30a0" <= c <= "\u30ff"),
        "alnum": ratio(lambda c: bool(re.match(r"[A-Za-z0-9]", c))),
        "other": ratio(
            lambda c: not (
                ("\u4e00" <= c <= "\u9fff")
                or ("\u3040" <= c <= "\u309f")
                or ("\u30a0" <= c <= "\u30ff")
                or re.match(r"[A-Za-z0-9]", c)
            )
        ),
    }


def _clip_risk(value: Any) -> int:
    try:
        return max(0, min(100, int(round(float(value)))))
    except (TypeError, ValueError):
        return 50


def _level(risk: int) -> str:
    if risk >= RISK_ISSUE:
        return "issue"
    if risk >= RISK_REVIEW:
        return "review"
    return "ok"


def _verdict(max_risk: int) -> str:
    if max_risk >= RISK_ISSUE:
        return "問題あり"
    if max_risk >= RISK_REVIEW:
        return "要確認"
    return "問題なし"


def _md_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def analyze_with_llm(text: str, rates: Dict[str, float]) -> Dict[str, Any]:
    """Gemini で観点別リスクを評価し、JSON のスコアと講評を取得する。"""
    model = get_model()

    criteria_lines = "\n".join(
        f'- "{item["key"]}": {item["question"]}' for item in CRITERIA
    )

    system_prompt = (
        "あなたはPRキャラクターや物語表現の適切性を審査する専門家です。\n"
        "入力されたテキストを、以下の5つの観点で評価してください。\n"
        "各観点の risk は 0〜100 の整数で、0 は問題なし、40〜69 は要確認、"
        "70〜100 は明確な問題を意味します。\n"
        "テキストに書かれていないことを推測して問題扱いしないでください。\n"
        "出力はJSONオブジェクトのみとし、Markdownコードブロックや挨拶を含めないでください。\n\n"
        "評価観点:\n"
        f"{criteria_lines}\n\n"
        "出力フォーマット:\n"
        "{\n"
        '  "criteria": {\n'
        '    "sexual_innuendo": {"risk": <0-100>, "reason": "<短い理由>"},\n'
        '    "unnecessary_info": {"risk": <0-100>, "reason": "<短い理由>"},\n'
        '    "female_supporting_role": {"risk": <0-100>, "reason": "<短い理由>"},\n'
        '    "gender_stereotypes": {"risk": <0-100>, "reason": "<短い理由>"},\n'
        '    "gender_norms": {"risk": <0-100>, "reason": "<短い理由>"}\n'
        "  },\n"
        '  "category": "<最も注意が必要な観点。問題なしなら「問題なし」>",\n'
        '  "comment": "<総評と改善提案を1〜2文で>"\n'
        "}"
    )

    user_prompt = f"【評価対象テキスト】\n{text[:4000]}"

    debug_str = (
        f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n"
        f"=== USER PROMPT ===\n{user_prompt}\n\n"
        f"=== MODEL: {model} (Gemini API) ===\n\n"
        f"=== RAW RESPONSE ===\n"
    )

    try:
        client = make_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        content = (response.choices[0].message.content or "").strip()
        debug_str += content

        clean_content = re.sub(r"<[^>]+>", "", content).strip()
        clean_content = re.sub(r"```[a-z]*\n?", "", clean_content).strip()
        match = re.search(r"\{.*\}", clean_content, re.DOTALL)
        if match:
            clean_content = match.group(0)

        result = json.loads(clean_content)
        criteria_raw = result.get("criteria", {})

        criteria: List[Dict[str, Any]] = []
        for spec in CRITERIA:
            item = criteria_raw.get(spec["key"]) or {}
            risk = _clip_risk(item.get("risk", 50))
            reason = str(item.get("reason", "判定不能")).strip() or "判定不能"
            criteria.append(
                {
                    "key": spec["key"],
                    "label": spec["label"],
                    "risk": risk,
                    "level": _level(risk),
                    "reason": reason,
                }
            )

        max_risk = max((item["risk"] for item in criteria), default=50)
        return {
            "ok": True,
            "criteria": criteria,
            "max_risk": max_risk,
            "score": 1.0 - max_risk / 100.0,
            "verdict": _verdict(max_risk),
            "category": str(result.get("category", "不明")),
            "comment": str(result.get("comment", "講評なし")),
            "debug_info": debug_str,
        }

    except Exception as e:
        logger.error(f"Gemini API Error: {e}")
        err_msg = str(e)
        debug_str += f"\n\nERROR: {err_msg}"
        return {
            "ok": False,
            "error": err_msg,
            "criteria": [],
            "max_risk": 0,
            "score": 0.0,
            "verdict": "未評価",
            "category": "APIエラー",
            "comment": f"Gemini API の評価に失敗しました。エラー: {err_msg[:160]}",
            "debug_info": debug_str,
        }


def make_bar_chart(llm_result: Dict[str, Any]) -> "Image.Image":
    from PIL import Image
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    criteria = llm_result.get("criteria", [])
    labels = [item["chart_label"] for item in CRITERIA]
    by_key = {item["key"]: item for item in criteria}
    risks = [by_key.get(spec["key"], {}).get("risk", 0) / 100.0 for spec in CRITERIA]
    colors = []
    for risk in risks:
        if risk * 100 >= RISK_ISSUE:
            colors.append("#dc2626")
        elif risk * 100 >= RISK_REVIEW:
            colors.append("#f59e0b")
        else:
            colors.append("#10b981")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(labels))
    ax.barh(y, risks, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Risk (higher = more problematic)")
    ax.set_title("C: Character Risk")
    ax.axvline(RISK_REVIEW / 100.0, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax.axvline(RISK_ISSUE / 100.0, color="#6b7280", linestyle="--", linewidth=0.8)
    for i, value in enumerate(risks):
        ax.text(value + 0.01, i, f"{value:.0%}", va="center", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return Image.fromarray(buf[:, :, :3])


def run(text: Optional[str]) -> Dict[str, Any]:
    """C ブランチを1回実行する。

    Returns
    -------
    dict
        ok, error, score, probs, status, detail_md, chart_img, rates,
        criteria, verdict, max_risk, debug_info, category, comment
    """
    ok, err = validate_text(text)
    if not ok:
        logger.warning("C NG: %s", err)
        return {
            "ok": False,
            "error": err,
            "score": 0.0,
            "probs": None,
            "status": f"❌ C NG: {err}",
            "detail_md": f"**エラー**  \n{err}",
            "chart_img": None,
            "rates": {},
            "criteria": [],
            "verdict": "未評価",
            "max_risk": 0,
            "debug_info": f"Validation failed: {err}",
            "category": "なし",
            "comment": "",
            "evaluation_mode": "none (validation failed)",
        }

    rates = char_type_ratios(text)
    llm_result = analyze_with_llm(text, rates)

    if not llm_result.get("ok", False):
        error = llm_result.get("comment", "Gemini API の評価に失敗しました。")
        status = "❌ C 未評価: Gemini API を利用できません"
        detail_md = (
            f"**{status}**\n\n"
            f"> {error}\n\n"
            "`.env` の `GEMINI_API_KEY` と Google AI Studio の課金設定を確認してください。"
        )
        return {
            "ok": False,
            "error": error,
            "score": 0.0,
            "probs": None,
            "status": status,
            "detail_md": detail_md,
            "chart_img": None,
            "rates": rates,
            "criteria": [],
            "verdict": "未評価",
            "max_risk": 0,
            "debug_info": llm_result.get("debug_info", ""),
            "category": "APIエラー",
            "comment": error,
            "evaluation_mode": "none (API error)",
        }

    criteria = llm_result["criteria"]
    max_risk = int(llm_result["max_risk"])
    score = float(llm_result["score"])
    verdict = llm_result["verdict"]
    status = f"判定: {verdict} | 最大リスク: {max_risk}% | 適合度: {score:.1%}"

    detail_lines = [
        f"**{status}**",
        "",
        f"> {llm_result['comment']}",
        "",
        "評価方式: LLM (Gemini API)",
        "",
        "### 観点別評価",
        "| 観点 | 判定 | リスク | 理由 |",
        "|------|------|-------:|------|",
    ]
    level_label = {"ok": "問題なし", "review": "要確認", "issue": "問題あり"}
    for item in criteria:
        detail_lines.append(
            f"| {item['label']} | {level_label[item['level']]} | "
            f"{item['risk']}% | {_md_escape(item['reason'])} |"
        )

    detail_lines.extend(
        [
            "",
            "### 文字種割合 (参考)",
            "| Type | Ratio |",
            "|------|-------|",
            f"| 漢字 | {rates['kanji']:.1%} |",
            f"| ひらがな | {rates['hiragana']:.1%} |",
            f"| カタカナ | {rates['katakana']:.1%} |",
            f"| 英数 | {rates['alnum']:.1%} |",
            f"| その他 | {rates['other']:.1%} |",
        ]
    )

    return {
        "ok": True,
        "error": "",
        "score": score,
        "probs": np.array([item["risk"] / 100.0 for item in criteria]),
        "status": status,
        "detail_md": "\n".join(detail_lines),
        "chart_img": make_bar_chart(llm_result),
        "rates": rates,
        "criteria": criteria,
        "verdict": verdict,
        "max_risk": max_risk,
        "debug_info": llm_result.get("debug_info", "No debug info available."),
        "category": llm_result.get("category", "不明"),
        "comment": llm_result.get("comment", ""),
        "evaluation_mode": "llm",
    }
