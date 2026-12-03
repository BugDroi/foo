import { useState } from "react";
import { scoreC } from "../api";
import { CriteriaList, ImageCard, MarkdownView, StatusLine } from "../common";
import type { CResult, Health } from "../types";

export function CBranch({ health }: { health: Health | null }) {
  const [text, setText] = useState("");
  const [result, setResult] = useState<CResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const geminiReady = health?.gemini.configured ?? false;

  async function run() {
    if (!text.trim()) {
      setError("テキストを入力してください。");
      return;
    }
    setLoading(true);
    setError("");
    try {
      setResult(await scoreC(text));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="tab-panel">
      {!geminiReady && (
        <div className="notice">
          Gemini API キーが未設定です。<code>.env</code> に{" "}
          <code>GEMINI_API_KEY=...</code> を追加してサーバーを再起動してください。
          C は Gemini が無いと評価できないため、未評価として扱われます。
        </div>
      )}
      <div className="split">
        <div className="card">
          <h2>C — Character（テキスト）</h2>
          <p className="muted criteria-intro">
            キャラクター設定・セリフについて、次の5観点を 0〜100 のリスクで評価します
            （高いほど問題あり）。
          </p>
          <ul className="criteria-key">
            <li>キャラクター設定やセリフに性的なほのめかしがないか</li>
            <li>PRキャラクターとして不必要な情報が含まれていないか</li>
            <li>女性が男性を補助する役割として描かれていないか</li>
            <li>女性らしさ・男性らしさなどの固定的なイメージを強調していないか</li>
            <li>女性に対するジェンダー規範を再生産していないか</li>
          </ul>
          <label className="field-label">
            評価するテキスト
            <textarea
              rows={8}
              value={text}
              onChange={(event) => setText(event.target.value)}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                const files = event.dataTransfer.files;
                if (files && files.length > 0) {
                  const reader = new FileReader();
                  reader.onload = () => setText(String(reader.result ?? ""));
                  reader.readAsText(files[0]);
                  return;
                }
                const droppedText = event.dataTransfer.getData("text/plain");
                if (droppedText) {
                  setText(droppedText);
                }
              }}
              placeholder="キャラクター設定・セリフ・物語本文など。テキストのドラッグ&ドロップも可"
            />
          </label>
          <button type="button" className="primary" onClick={run} disabled={loading}>
            {loading ? "評価中..." : "C を実行"}
          </button>
          {error && <div className="error-box">{error}</div>}
        </div>

        <div className="card results">
          <h2>結果</h2>
          {result ? (
            <>
              <StatusLine status={result.status} ok={result.ok} />
              <div className="score-row">
                <div>
                  <span className="score-label">適合度（高いほど適切）</span>
                  <strong>{(result.score * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span className="score-label">判定</span>
                  <strong>{result.verdict || "—"}</strong>
                </div>
                <div>
                  <span className="score-label">最大リスク</span>
                  <strong>{result.maxRisk}%</strong>
                </div>
              </div>
              <CriteriaList criteria={result.criteria} />
              <ImageCard src={result.chart} alt="Character リスク" />
              <MarkdownView>{result.detailMarkdown}</MarkdownView>
              <details className="debug">
                <summary>デバッグ情報 (Gemini Prompt &amp; Response)</summary>
                <pre>{result.debugInfo}</pre>
              </details>
            </>
          ) : (
            <p className="muted">テキストを入力して「C を実行」を押してください。</p>
          )}
        </div>
      </div>
    </section>
  );
}
