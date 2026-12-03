import { useEffect, useState } from "react";
import { fetchHealth, fetchOptions } from "./api";
import { CBranch } from "./tabs/CBranch";
import { MergeTab } from "./tabs/MergeTab";
import { Overview } from "./tabs/Overview";
import { SBranch } from "./tabs/SBranch";
import type { Health, Options } from "./types";

type TabID = "overview" | "s" | "c" | "merge";

const TABS: Array<{ id: TabID; label: string }> = [
  { id: "overview", label: "概要・チュートリアル" },
  { id: "s", label: "S — Sexual（画像）" },
  { id: "c", label: "C — Character（テキスト）" },
  { id: "merge", label: "合算 · 改善レポート" },
];

export default function App() {
  const [tab, setTab] = useState<TabID>("overview");
  const [health, setHealth] = useState<Health | null>(null);
  const [options, setOptions] = useState<Options | null>(null);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    Promise.all([fetchHealth(), fetchOptions()])
      .then(([healthData, optionsData]) => {
        setHealth(healthData);
        setOptions(optionsData);
      })
      .catch((err: unknown) => {
        setLoadError(err instanceof Error ? err.message : String(err));
      });
  }, []);

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <div className="brand">SC Scanner</div>
          <div className="subtitle">Sexual / Character evaluation</div>
        </div>
        <div className="runtime-status">
          {health ? (
            <>
              <span className={`badge ${health.gemini.configured ? "ok" : "warn"}`}>
                Gemini: {health.gemini.configured ? health.gemini.model : "APIキー未設定"}
              </span>
              <span className={`badge ${health.clip.bundled ? "ok" : "neutral"}`}>
                CLIP: {health.clip.bundled ? "bundled" : "初回DL"}
              </span>
            </>
          ) : (
            <span className="badge neutral">接続確認中...</span>
          )}
        </div>
      </header>

      {loadError && (
        <div className="notice error">
          API に接続できません: {loadError}
          <br />
          <code>./run-web.sh</code> が起動しているか確認してください。
        </div>
      )}

      <nav className="tabs" aria-label="評価タブ">
        {TABS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={tab === item.id ? "tab active" : "tab"}
            onClick={() => setTab(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      <main>
        {tab === "overview" && <Overview />}
        {tab === "s" && <SBranch options={options} />}
        {tab === "c" && <CBranch health={health} />}
        {tab === "merge" && <MergeTab options={options} health={health} />}
      </main>
    </div>
  );
}
