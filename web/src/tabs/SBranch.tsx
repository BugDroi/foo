import { useEffect, useState } from "react";
import { scoreS } from "../api";
import { FilePicker, ImageCard, MarkdownView, Slider, StatusLine } from "../common";
import type { Options, SResult } from "../types";

export function SBranch({ options }: { options: Options | null }) {
  const [image, setImage] = useState<File | null>(null);
  const [target, setTarget] = useState("");
  const [alpha, setAlpha] = useState(0.4);
  const [gamma, setGamma] = useState(0.5);
  const [result, setResult] = useState<SResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!target && options?.heatmapTargets.length) {
      setTarget(options.heatmapTargets[0]);
    }
  }, [options, target]);

  async function run() {
    if (!image) {
      setError("画像を選択してください。");
      return;
    }
    setLoading(true);
    setError("");
    try {
      setResult(
        await scoreS({
          image,
          heatmapTarget: target,
          alpha,
          gamma,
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
      <div className="split">
        <div className="card">
          <h2>S — Sexual（画像）</h2>
          <FilePicker file={image} onChange={setImage} label="入力画像" />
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
          <button type="button" className="primary" onClick={run} disabled={loading}>
            {loading ? "解析中..." : "S を実行"}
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
                  <span className="score-label">非Safeラベル合計（参考・高いほど注意）</span>
                  <strong>{(result.score * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span className="score-label">Attention</span>
                  <strong>{(result.attnScore * 100).toFixed(1)}%</strong>
                </div>
              </div>
              <div className="image-grid two">
                <ImageCard src={result.chart} alt="分類スコア" />
                <ImageCard src={result.heatmap} alt="Attention ヒートマップ" />
              </div>
              <MarkdownView>{result.detailMarkdown}</MarkdownView>
            </>
          ) : (
            <p className="muted">画像を選んで「S を実行」を押してください。</p>
          )}
        </div>
      </div>
    </section>
  );
}
