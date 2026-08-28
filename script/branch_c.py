# =============================================
# C ブランチ: Character（テキスト判定） - LLM 統合版
# =============================================
"""文字種バランスの計算に加え、ローカルLLMAPIを用いて文章のキャラクター性・トーンをスコアリングする。"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from openai import OpenAI

logger = logging.getLogger("snc.c")

BASE_URL = "http://127.0.0.1:8080/v1"
LLM_DIR = Path(__file__).resolve().parent.parent / "llm"
_server_process = None

# モデル名は環境変数 SNC_LLM_MODEL で上書き可能（デフォルト: sarashina2.2-3b-instruct）
_DEFAULT_MODEL = "sarashina2.2-3b-instruct"
LLM_MODEL = os.environ.get("SNC_LLM_MODEL", _DEFAULT_MODEL)

# LLMによる評価項目ラベル
LLM_LABELS = [
    ("friendly", "Friendly (親しみやすさ)", "#ff7043"),
    ("expert", "Expert (専門性)", "#5c6bc0"),
    ("passion", "Passion (情熱)", "#ef5350"),
]

def ensure_llm_server(timeout: int = 90) -> bool:
    """LLMサーバーが動いていなければ自動起動する。

    llamafile + 3B量子化モデルの初回ロードに60〜90秒かかる場合があるため、
    デフォルトタイムアウトを90秒に設定している。
    ログは llm/server.log に出力する。
    """
    global _server_process
    client = OpenAI(base_url=BASE_URL, api_key="sk-no-key-required", timeout=2.0)
    try:
        client.models.list()
        return True
    except Exception:
        pass

    is_windows = platform.system() == "Windows"
    run_script = LLM_DIR / ("run.bat" if is_windows else "run.sh")
    if not run_script.exists():
        logger.error(f"起動スクリプトが見つかりません: {run_script}")
        return False

    log_path = LLM_DIR / "server.log"
    logger.info(f"🚀 LLM サーバーをバックグラウンドで自動起動します... ({run_script})")
    logger.info(f"   ログ出力先: {log_path}")
    cmd = [str(run_script)] if is_windows else ["bash", str(run_script)]
    try:
        log_file = open(log_path, "a", encoding="utf-8")
        _server_process = subprocess.Popen(
            cmd,
            cwd=str(LLM_DIR),
            stdout=log_file,
            stderr=log_file,
        )
    except Exception as e:
        logger.error(f"❌ LLM サーバー起動失敗: {e}")
        return False

    # 起動待機（最大 timeout 秒、2秒ごとにポーリング）
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            client.models.list()
            elapsed = time.time() - start_time
            logger.info(f"✅ LLM サーバーが正常に起動しました（{elapsed:.1f}秒）")
            return True
        except Exception:
            time.sleep(2)

    logger.error(f"❌ LLM サーバーの起動待機がタイムアウトしました（{timeout}秒）")
    return False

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
    """各文字種の割合 (0-1)。空白除外。既存の指標として残す。"""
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


def fallback_character_analysis(text: str, rates: Dict[str, float]) -> Dict[str, Any]:
    """LLM が使えないときのローカルフォールバック推定。"""
    lower = text.lower()
    sentence_count = max(1, len(re.split(r"[。！？.!?]\s*", text)))
    avg_len = len(text.replace("\n", "")) / max(1, sentence_count)

    friendly = 0.5
    expert = 0.5
    passion = 0.45

    if re.search(r"(です|ます|よろしく|ありがとうございます|ぜひ|みんな|あなた|私)", text):
        friendly += 0.2
    if re.search(r"(！|！！|\!\!)", text):
        passion += 0.2
    if re.search(r"(を用いる|技術|分析|評価|基準|設計|条件|要件|定義)", text):
        expert += 0.25
    if re.search(r"(最高|熱い|感動|情熱|大切|頑張り|愛|応援)", lower):
        passion += 0.2
    if re.search(r"(だれ|どんな|ですか|可能|必要|なぜ)", lower):
        friendly += 0.1
    if rates.get("hiragana", 0.0) > 0.7:
        friendly += 0.15
    if rates.get("alnum", 0.0) > 0.45:
        expert += 0.1
    if avg_len < 25:
        friendly += 0.1
    if avg_len > 80:
        expert += 0.1

    friendly = float(np.clip(friendly, 0.0, 1.0))
    expert = float(np.clip(expert, 0.0, 1.0))
    passion = float(np.clip(passion, 0.0, 1.0))

    if friendly > 0.72 and passion > 0.6:
        category = "カジュアル"
    elif expert > 0.68:
        category = "フォーマル"
    elif passion > 0.7:
        category = "詩的"
    else:
        category = "アカデミック"

    comment = "LLMが利用できないため、文字種比率と文体のヒューリスティクスでフォールバック評価しました。"
    return {
        "ok": True,
        "friendly": friendly,
        "expert": expert,
        "passion": passion,
        "category": category,
        "comment": comment,
        "debug_info": "Fallback heuristic evaluation",
    }


def analyze_with_llm(text: str, rates: Dict[str, float]) -> Dict[str, Any]:
    """LLMを用いてテキストを評価し、JSONフォーマットのスコアと講評を取得する。

    Returns
    -------
    dict
        ok, friendly, expert, passion, category, comment, debug_info
        失敗時は ok=False で各スコアはフォールバック値（0.5）を返す。
    """
    client = OpenAI(base_url=BASE_URL, api_key="sk-no-key-required", timeout=60.0)

    # 文字種データをプロンプトに組み込む
    rates_str = (
        f"漢字: {rates['kanji']:.1%}, ひらがな: {rates['hiragana']:.1%}, "
        f"カタカナ: {rates['katakana']:.1%}, 英数: {rates['alnum']:.1%}"
    )

    system_prompt = (
        "あなたは文章のトーン＆マナーを評価する優秀な編集者です。\n"
        "入力されたテキストを分析し、以下のJSONフォーマットのみを出力してください。\n"
        "絶対に守るルール:\n"
        "- ```json のようなMarkdownコードブロック記号を使わない\n"
        "- </s> や <|end|> などのトークンを含めない\n"
        "- 挨拶・説明・補足など、JSON以外のテキストを一切含めない\n"
        "- 出力はJSONオブジェクト { } の中身だけにする\n\n"
        "出力フォーマット:\n"
        "{\n"
        '  "scores": {\n'
        '    "friendly": <親しみやすさ (0-100の整数)>,\n'
        '    "expert": <専門性 (0-100の整数)>,\n'
        '    "passion": <情熱 (0-100の整数)>\n'
        "  },\n"
        '  "category": "<カジュアル・フォーマル・アカデミック・詩的・機械的 のいずれか1つ>",\n'
        '  "comment": "<改善のための短い講評を1文で>"\n'
        "}"
    )

    user_prompt = (
        f"【文字種データ（参考）】\n{rates_str}\n\n"
        f"【評価対象テキスト】\n{text[:2000]}"
    )

    debug_str = (
        f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n"
        f"=== USER PROMPT ===\n{user_prompt}\n\n"
        f"=== MODEL: {LLM_MODEL} ===\n\n"
        f"=== RAW RESPONSE ===\n"
    )

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=150,
        )
        content = response.choices[0].message.content.strip()
        debug_str += content

        # </s> や <|end|> などのトークン文字列を除去
        clean_content = re.sub(r"<[^>]+>", "", content).strip()
        # Markdownコードブロック記号の除去
        clean_content = re.sub(r"```[a-z]*\n?", "", clean_content).strip()
        # 最初の { から最後の } までを抽出
        match = re.search(r'\{.*\}', clean_content, re.DOTALL)
        if match:
            clean_content = match.group(0)

        result = json.loads(clean_content)

        # 必須キーの存在チェックと型変換
        scores = result.get("scores", {})
        friendly = min(100, max(0, int(scores.get("friendly", 50))))
        expert = min(100, max(0, int(scores.get("expert", 50))))
        passion = min(100, max(0, int(scores.get("passion", 50))))

        return {
            "ok": True,
            "friendly": friendly / 100.0,
            "expert": expert / 100.0,
            "passion": passion / 100.0,
            "category": str(result.get("category", "不明")),
            "comment": str(result.get("comment", "講評なし")),
            "debug_info": debug_str
        }

    except Exception as e:
        logger.error(f"LLM API Error: {e}")
        err_msg = str(e)
        debug_str += f"\n\nERROR: {err_msg}"
        # LLMサーバーが落ちているか、JSONパースエラーの場合のフォールバック
        return {
            "ok": False,
            "friendly": 0.5,
            "expert": 0.5,
            "passion": 0.5,
            "category": "APIエラー",
            "comment": f"LLM評価に失敗しました（サーバー未起動かタイムアウト）。エラー: {err_msg[:80]}",
            "debug_info": debug_str
        }


def make_bar_chart(llm_result: Dict[str, Any]) -> "Image.Image":
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [x[1] for x in LLM_LABELS]
    keys = [x[0] for x in LLM_LABELS]
    colors = [x[2] for x in LLM_LABELS]
    
    probs = [llm_result.get(k, 0.0) for k in keys]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    y = np.arange(len(labels))
    ax.barh(y, probs, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("C: LLM Character Evaluation")
    for i, v in enumerate(probs):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8)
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
        ok, error, score, probs, status, detail_md,
        chart_img, rates, debug_info, category, comment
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
            "debug_info": f"Validation failed: {err}",
            "category": "なし",
            "comment": "",
        }

    # 1. 既存の文字種比率を計算
    rates = char_type_ratios(text)
    
    # 2. LLMサーバー疎通確認（必要なら自動起動）
    ensure_llm_server()

    # 3. LLMによる定性・定量評価
    llm_result = analyze_with_llm(text, rates)
    if not llm_result.get("ok", False):
        logger.warning("C branch: LLM評価失敗。フォールバック評価を利用します")
        llm_result = fallback_character_analysis(text, rates)

    # 4. 合算用の代表スコア: friendly をベースに passion で補正
    #    LLM失敗時もフォールバック値でスコアを計算し ok=True で返す
    #    （UIがクラッシュしないよう、合算側で重み利用可能にする）
    score = float(llm_result["friendly"] * 0.7 + llm_result["passion"] * 0.3)

    # LLM失敗時はステータスに警告を表示
    if llm_result["ok"]:
        status = f"Category: {llm_result['category']} | Score: {score:.1%}"
    else:
        status = f"⚠️ LLM評価失敗 (Fallback) | Score: {score:.1%}"

    # LLMの確率分布（旧probsの代替としてUIの互換性を保つために配列化）
    probs = np.array([llm_result["friendly"], llm_result["expert"], llm_result["passion"]])

    lines = [
        f"**{status}**",
        "",
        f"> {llm_result['comment']}",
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
    detail_md = "\n".join(lines)

    return {
        "ok": True,
        "error": "",
        "score": score,
        "probs": probs,
        "status": status,
        "detail_md": detail_md,
        "chart_img": make_bar_chart(llm_result),
        "rates": rates,
        "debug_info": llm_result.get("debug_info", "No debug info available."),
        "category": llm_result.get("category", "不明"),
        "comment": llm_result.get("comment", ""),
    }


