export function Overview() {
  return (
    <section className="tab-panel">
      <div className="card overview">
        <h1>SC Scanner</h1>
        <p>
          画像とテキストの表現特徴を、実装されている分析手法の範囲で評価するツールです。
        </p>
        <h2>2つの評価指標</h2>
        <ul>
          <li>
            <strong>S</strong>: 画像に含まれる視覚的特徴を CLIP のラベル類似度で分析し、
              注目領域ヒートマップを出力します（炎上確率ではありません）。
          </li>
          <li>
            <strong>C (Character)</strong>: キャラクター設定・セリフ・物語表現を
            Gemini API で5観点（性的なほのめかし、PRに不必要な情報、女性の補助的役割、
            固定的な性別イメージ、ジェンダー規範の再生産）から評価します。
          </li>
        </ul>
        <h2>使い方</h2>
        <ol>
          <li>上部のタブから S / C / 合算 を選択します。</li>
          <li>画像やテキストを入力して実行ボタンを押します。</li>
          <li>合算タブで改善レポートを確認できます。</li>
        </ol>
        <p className="muted">
          Gemini API キーはサーバー側の <code>.env</code> から読み込まれ、
          ブラウザには公開されません。
        </p>
      </div>
    </section>
  );
}
