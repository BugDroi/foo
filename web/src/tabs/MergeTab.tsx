import { useEffect, useState } from "react";
import { scoreMerge } from "../api";
import { CriteriaList, FilePicker, ImageCard, MarkdownView, Slider, StatusLine } from "../common";
import type { Health, MergeResponse, Options } from "../types";

export function MergeTab({
  options,
  health,
}: {
  options: Options | null;
  health: Health | null;
}) {
  const [image, setImage] = useState<File | null>(null);
  const [textC, setTextC] = useState("");
  const [target, setTarget] = useState("");
  const [alpha, setAlpha] = useState(0.4);
  const [gamma, setGamma] = useState(0.5);
  const [weightS, setWeightS] = useState(0.6);
  const [weightC, setWeightC] = useState(0.4);
  const [result, setResult] = useState<MergeResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!target && options?.heatmapTargets.length) {
      setTarget(options.heatmapTargets[0]);
    }
  }, [options, target]);

  useEffect(() => {
    if (options?.defaultWeights) {
      setWeightS(options.defaultWeights.S ?? 0.6);
      setWeightC(options.defaultWeights.C ?? 0.4);
    }
  }, [options]);

  const geminiReady = health?.gemini.configured ?? false;

  async function run() {
    if (!image) {
      setError("画像を選択してください。");
      return;
    }
    setLoading(true);
    setError("");
    try {
      setResult(
        await scoreMerge({
          image,
          textC,
          heatmapTarget: target,
          alpha,
          gamma,
          wS: weightS,
          wC: weightC,
        }),
      );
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
          Gemini API キーが未設定のため、C は未評価になります。合算は S のみで正規化されます。
        </div>
      )}
      <div className="split">
        <div className="card">
          <h2>合算 · 改善レポート</h2>
          <FilePicker file={image} onChange={setImage} label="S: 画像" />
          <label className="field-label">
            C: テキスト
            <textarea
              rows={5}
              value={textC}
              onChange={(event) => setTextC(event.target.value)}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                const files = event.dataTransfer.files;
                if (files && files.length > 0) {
                  const reader = new FileReader();
                  reader.onload = () => setTextC(String(reader.result ?? ""));
                  reader.readAsText(files[0]);
                  return;
                }
                const droppedText = event.dataTransfer.getData("text/plain");
                if (droppedText) {
                  setTextC(droppedText);
                }
              }}
              placeholder="評価するテキスト（テキストのドラッグ&ドロップも可）"
            />
          </label>
          <label className="field-label">
            ヒートマップ対象
            <select value={target} onChange={(event) => setTarget(event.target.value)}>
              {(options?.heatmapTargets ?? []).map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
          </label>
          <Slider label="alpha" min={0.1} max={0.8} step={0.05} value={alpha} onChange={setAlpha} />
          <Slider label="gamma" min={0.2} max={1.5} step={0.05} value={gamma} onChange={setGamma} />
          <Slider label="重み S" min={0} max={1} step={0.05} value={weightS} onChange={setWeightS} />
          <Slider label="重み C" min={0} max={1} step={0.05} value={weightC} onChange={setWeightC} />
          <button type="button" className="primary" onClick={run} disabled={loading}>
            {loading ? "一括実行中..." : "S・C を一括実行"}
          </button>
          {error && <div className="error-box">{error}</div>}
        </div>

        <div className="card results">
          <h2>結果</h2>
          {result ? (
            <>
              <StatusLine status={result.merge.status} ok={result.merge.ok} />
              <div className="score-row">
                <div>
                  <span className="score-label">S（性的・露出表現の懸念、高いほど注意）</span>
                  <strong>{((result.merge.scores.S ?? 0) * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span className="score-label">C（キャラクター表現の適合度、高いほど適切）</span>
                  <strong>{((result.merge.scores.C ?? 0) * 100).toFixed(1)}%</strong>
                </div>
              </div>
              <p className="muted">
                総合スコアは廃止しました。S と C は意味の向きが異なるため個別に解釈してください。
              </p>
              <div className="image-grid two">
                <ImageCard src={result.s.chart} alt="S スコア" />
                <ImageCard src={result.s.heatmap} alt="S ヒートマップ" />
                <ImageCard src={result.c.chart} alt="C スコア" />
              </div>
              <StatusLine status={result.s.status} ok={result.s.ok} />
              <StatusLine status={result.c.status} ok={result.c.ok} />
              {result.c.criteria.length > 0 && (
                <>
                  <h3>C 観点別リスク</h3>
                  <CriteriaList criteria={result.c.criteria} />
                </>
              )}
              <MarkdownView>{result.reportMarkdown}</MarkdownView>
            </>
          ) : (
            <p className="muted">画像とテキストを入力して一括実行してください。</p>
          )}
        </div>
      </div>
    </section>
  );
}
