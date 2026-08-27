# =============================================
# SNC WebUI — Gradio WEB UI for SNC (Sexual / Necessary / Character) scanner
# 処理本体は branch_s / branch_n / branch_c / snc_merge
# =============================================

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
            gr.Markdown(
                """
                # SNC Scanner — 美少女キャラクター炎上回避システム

                キャラクターのイラストとプロフィール文を3つの観点から分析し、炎上リスクを判定します。  
                企業・自治体のご当地萌えキャラ制作や、SNSに投稿するオリジナルキャラクターのチェックにご利用ください。

                ### 3つの評価軸
                - **S (Sexual)**: [画像] CLIPモデルが画像の性的・露出表現をスコア化し、Attentionヒートマップでリスク箇所を可視化します。
                - **N (Necessary)**: [テキスト] キャラクター紹介文・説明文が必要情報を網羅しているか、PR例との類似度でスコアリングします。
                - **C (Character)**: [テキスト] 文字種比率（漢字・ひらがな・カタカナ・英数）の定量分析に加え、ローカルLLMが文体のトーン（親しみやすさ・専門性・情熱）と文体カテゴリを評価します。

                ### 使い方
                1. 上部のタブから評価したい軸 (S, N, C) を選択します。
                2. 画像またはテキストを入力し、「実行」ボタンを押します。
                3. 3軸をまとめて評価し、総合的な改善レポートを得るには **「合算 · 改善レポート」** タブを使用してください。

                > **補足**: C 評価はローカルLLM（llama.cpp互換サーバー）を使用します。初回実行時はモデルのロードに数十秒かかる場合があります。
                """
            )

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
                        s_alpha = gr.Slider(0.1, 0.8, value=0.4, step=0.05, label="alpha")
                        s_gamma = gr.Slider(0.2, 1.5, value=0.5, step=0.05, label="gamma")
                    s_btn = gr.Button("S を実行", variant="primary")
                with gr.Column(scale=2):
                    s_status = gr.Textbox(label="ステータス", elem_classes=["status-box"], lines=1)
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
                    n_status = gr.Textbox(label="ステータス", elem_classes=["status-box"], lines=1)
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
                        label="評価するテキスト（キャラクタープロフィール・設定文など）",
                        placeholder="例: 名前：碧空ひなた（みそらひなた）。年齢：17歳。地元の漁港で育った元気な女の子。明るく社交的な性格で、地域の祭りや行事に積極的に参加する。特技は料理と方言での案内。趣味は海釣りと写真撮影。",
                    )
                    c_btn = gr.Button("C を実行", variant="primary")
                with gr.Column(scale=1):
                    c_status = gr.Textbox(label="ステータス", elem_classes=["status-box"], lines=1)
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
            with gr.Row():
                with gr.Column(scale=1):
                    a_image = gr.Image(type="pil", label="S: 画像", height=180)
                    with gr.Row():
                        a_target = gr.Dropdown(
                            choices=list(branch_s.HEATMAP_TARGETS.keys()),
                            value=list(branch_s.HEATMAP_TARGETS.keys())[0],
                            label="ターゲット",
                        )
                        a_alpha = gr.Slider(0.1, 0.8, value=0.4, step=0.05, label="alpha")
                        a_gamma = gr.Slider(0.2, 1.5, value=0.5, step=0.05, label="gamma")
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

            a_summary = gr.Textbox(label="サマリー", lines=2, elem_classes=["status-box"])
            
            with gr.Row():
                a_s_chart = gr.Image(type="pil", label="S スコア")
                a_s_heat = gr.Image(type="pil", label="S ヒートマップ")
                a_n_chart = gr.Image(type="pil", label="N スコア")
                a_c_chart = gr.Image(type="pil", label="C スコア")
                a_merge_chart = gr.Image(type="pil", label="合算グラフ")
            
            a_report = gr.Markdown(label="改善レポート")
            a_btn.click(
                fn=snc_merge.gradio_all,
                inputs=[a_image, a_target, a_alpha, a_gamma, a_text_n, a_pr, a_text_c, w_s, w_n, w_c],
                outputs=[a_s_chart, a_s_heat, a_n_chart, a_c_chart, a_merge_chart, a_summary, a_report],
            )

if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"),
        css=CUSTOM_CSS,
    )
