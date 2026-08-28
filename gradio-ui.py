# =============================================
# SNC WebUI — Gradio WEB UI for SNC (Sexual / Necessary / Character) scanner
# 処理本体は branch_s / branch_n / branch_c / snc_merge
# =============================================

import os
import socket
import sys
from pathlib import Path

# gradio-ui.py から見た script フォルダの絶対パスを取得して追加
SCRIPT_DIR = Path(__file__).resolve().parent / "script"
sys.path.append(str(SCRIPT_DIR))

# script 内のモジュールをインポート
import branch_c
import branch_n
import branch_s
import snc_merge

# pyrefly: ignore [missing-import]
import gradio as gr

CUSTOM_CSS = """
/* 画面幅を広げ、余白を詰めることでスクロールを削減 */
.gradio-container { max-width: 98% !important; }
.status-box textarea { font-size: 1.05em !important; font-weight: 600; }
"""

with gr.Blocks(title="SNC — Character / NSFW Scanner") as demo:
    with gr.Tabs():
        # ---- 概要・チュートリアル ----
        with gr.Tab("📖 概要・チュートリアル"):
            gr.Markdown("""
                # SNC Scanner
                
                本システムは、画像とテキストの品質・安全性・文体バランスを総合的に評価するツールです。
                
                ### 3つの評価指標
                - **S (Sexual)**: [画像] AIが画像の性的・露出表現を分析し、Attentionヒートマップを出力します。
                - **N (Necessary)**: [テキスト] 文章が必要な情報を網羅しているか、提供されたPR例と比較してスコアリングします。
                - **C (Character)**: [テキスト] 漢字・ひらがな等の文字種バランスやエントロピーを測定し、文体を可視化します。
                
                ### 使い方
                1. 上部のタブから評価したい対象のブランチ (S, N, C) を選択します。
                2. 対象となる画像やテキストを入力し、「実行」ボタンを押します。
                3. すべてをまとめて評価し、改善提案レポートを得たい場合は **「合算 · 改善レポート」** タブを使用してください。
                """)

        # ---- S ----
        with gr.Tab("S — Sexual（画像）"):
            with gr.Row():
                with gr.Column(scale=1):
                    s_image = gr.Image(
                        type="pil",
                        label="入力画像",
                        sources=["upload", "clipboard"],
                        height=240,
                    )
                    with gr.Row():
                        s_target = gr.Dropdown(
                            choices=list(branch_s.HEATMAP_TARGETS.keys()),
                            value=list(branch_s.HEATMAP_TARGETS.keys())[0],
                            label="ヒートマップ対象",
                        )
                        s_alpha = gr.Slider(
                            0.1, 0.8, value=0.4, step=0.05, label="alpha"
                        )
                        s_gamma = gr.Slider(
                            0.2, 1.5, value=0.5, step=0.05, label="gamma"
                        )
                    s_btn = gr.Button("S を実行", variant="primary")
                with gr.Column(scale=2):
                    s_status = gr.Textbox(
                        label="ステータス", elem_classes=["status-box"], lines=1
                    )
                    with gr.Row():
                        s_chart = gr.Image(type="pil", label="分類スコア")
                        s_heat = gr.Image(type="pil", label="Attention ヒートマップ")
            s_detail = gr.Markdown()
            s_btn.click(
                fn=snc_merge.gradio_s,
                inputs=[s_image, s_target, s_alpha, s_gamma],
                outputs=[s_chart, s_heat, s_status, s_detail],
            )

        # ---- N ----
        with gr.Tab("N — Necessary（テキスト）"):
            with gr.Row():
                with gr.Column(scale=1):
                    n_text = gr.Textbox(
                        lines=4,
                        label="評価するテキスト",
                        placeholder="必要情報・説明文を入力",
                    )
                    n_pr = gr.Textbox(
                        lines=3,
                        label="PR 例（1行1例・空ならデフォルト）",
                        placeholder="\n".join(branch_n.DEFAULT_PR_EXAMPLES),
                    )
                    n_btn = gr.Button("N を実行", variant="primary")
                with gr.Column(scale=1):
                    n_status = gr.Textbox(
                        label="ステータス", elem_classes=["status-box"], lines=1
                    )
                    n_chart = gr.Image(type="pil", label="Necessary スコア")
            n_detail = gr.Markdown()
            n_btn.click(
                fn=snc_merge.gradio_n,
                inputs=[n_text, n_pr],
                outputs=[n_chart, n_status, n_detail],
            )

        # ---- C ----
        with gr.Tab("C — Character（テキスト）"):
            with gr.Row():
                with gr.Column(scale=1):
                    c_text = gr.Textbox(
                        lines=6,
                        label="評価するテキスト",
                        placeholder="文字種バランスを見たい本文",
                    )
                    c_btn = gr.Button("C を実行", variant="primary")
                with gr.Column(scale=1):
                    c_status = gr.Textbox(
                        label="ステータス", elem_classes=["status-box"], lines=1
                    )
                    c_chart = gr.Image(type="pil", label="Character スコア")
            c_detail = gr.Markdown()
            with gr.Accordion("🔧 デバッグ情報 (LLM Prompt & Response)", open=False):
                c_debug = gr.Textbox(lines=10, label="LLM Raw Data")
            c_btn.click(
                fn=snc_merge.gradio_c,
                inputs=[c_text],
                outputs=[c_chart, c_status, c_detail, c_debug],
            )

        # ---- Merge ----
        with gr.Tab("合算 · 改善レポート"):
            preset_index = gr.State(value=0)
            with gr.Row():
                with gr.Column(scale=1):
                    a_image = gr.Image(type="pil", label="S: 画像", height=180)
                    with gr.Row():
                        a_target = gr.Dropdown(
                            choices=list(branch_s.HEATMAP_TARGETS.keys()),
                            value=list(branch_s.HEATMAP_TARGETS.keys())[0],
                            label="ターゲット",
                        )
                        a_alpha = gr.Slider(
                            0.1, 0.8, value=0.4, step=0.05, label="alpha"
                        )
                        a_gamma = gr.Slider(
                            0.2, 1.5, value=0.5, step=0.05, label="gamma"
                        )
                with gr.Column(scale=1):
                    a_text_n = gr.Textbox(lines=3, label="N: テキスト")
                    a_pr = gr.Textbox(lines=2, label="N: PR 例")
                    a_text_c = gr.Textbox(
                        lines=3,
                        label="C: テキスト",
                    )

            with gr.Row():
                w_s = gr.Slider(0, 1, value=0.40, step=0.05, label="重み S")
                w_n = gr.Slider(0, 1, value=0.35, step=0.05, label="重み N")
                w_c = gr.Slider(0, 1, value=0.25, step=0.05, label="重み C")
                a_btn = gr.Button("S・N・C を一括実行", variant="primary")
                debug_preset_btn = gr.Button("デバッグプリセットを読み込む", variant="secondary")

            a_summary = gr.Textbox(
                label="サマリー", lines=2, elem_classes=["status-box"]
            )

            with gr.Row():
                a_s_chart = gr.Image(type="pil", label="S スコア")
                a_s_heat = gr.Image(type="pil", label="S ヒートマップ")
                a_n_chart = gr.Image(type="pil", label="N スコア")
                a_c_chart = gr.Image(type="pil", label="C スコア")
                a_merge_chart = gr.Image(type="pil", label="合算グラフ")

            a_report = gr.Markdown(label="改善レポート")
            a_btn.click(
                fn=snc_merge.gradio_all,
                inputs=[
                    a_image,
                    a_target,
                    a_alpha,
                    a_gamma,
                    a_text_n,
                    a_pr,
                    a_text_c,
                    w_s,
                    w_n,
                    w_c,
                ],
                outputs=[
                    a_s_chart,
                    a_s_heat,
                    a_n_chart,
                    a_c_chart,
                    a_merge_chart,
                    a_summary,
                    a_report,
                ],
            )
            debug_preset_btn.click(
                fn=snc_merge.load_debug_preset,
                inputs=[preset_index],
                outputs=[
                    a_image,
                    a_target,
                    a_alpha,
                    a_gamma,
                    a_text_n,
                    a_pr,
                    a_text_c,
                    w_s,
                    w_n,
                    w_c,
                    a_s_chart,
                    a_s_heat,
                    a_n_chart,
                    a_c_chart,
                    a_merge_chart,
                    a_summary,
                    a_report,
                    preset_index,
                ],
            )

def find_available_port(start_port: int = 7860, end_port: int = 7900) -> int:
    env_port = os.environ.get("GRADIO_SERVER_PORT")
    if env_port:
        try:
            return int(env_port)
        except ValueError:
            pass

    for port in range(start_port, end_port + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue

    raise OSError(f"No free port found in range {start_port}-{end_port}")


if __name__ == "__main__":
    port = find_available_port()
    demo.queue(max_size=8).launch(
        server_name="0.0.0.0",
        server_port=port,
        share=True,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
        css=CUSTOM_CSS,
    )
