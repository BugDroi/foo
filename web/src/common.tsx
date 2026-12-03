import { useEffect, useState } from "react";
import type { DragEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type { CCriterion } from "./types";

export function MarkdownView({ children }: { children: string }) {
  if (!children) {
    return null;
  }
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{children}</ReactMarkdown>
    </div>
  );
}

export function StatusLine({
  status,
  ok,
}: {
  status: string;
  ok: boolean;
}) {
  return (
    <div className={`status-line ${ok ? "is-ok" : "is-error"}`}>{status}</div>
  );
}

export function ImageCard({
  src,
  alt,
}: {
  src: string | null;
  alt: string;
}) {
  return (
    <figure className="image-card">
      <figcaption>{alt}</figcaption>
      {src ? (
        <img src={src} alt={alt} />
      ) : (
        <div className="image-empty">画像なし</div>
      )}
    </figure>
  );
}

const LEVEL_LABEL: Record<CCriterion["level"], string> = {
  ok: "問題なし",
  review: "要確認",
  issue: "問題あり",
};

export function CriteriaList({ criteria }: { criteria: CCriterion[] }) {
  if (!criteria.length) {
    return null;
  }
  return (
    <ul className="criteria-list">
      {criteria.map((item) => (
        <li key={item.key} className={`criterion ${item.level}`}>
          <div className="criterion-head">
            <span className="criterion-label">{item.label}</span>
            <span className={`level-pill ${item.level}`}>
              {LEVEL_LABEL[item.level]} · {item.risk}%
            </span>
          </div>
          <div className="risk-bar">
            <span style={{ width: `${item.risk}%` }} />
          </div>
          <p className="criterion-reason">{item.reason}</p>
        </li>
      ))}
    </ul>
  );
}

export function FilePicker({
  file,
  onChange,
  label,
}: {
  file: File | null;
  onChange: (file: File | null) => void;
  label: string;
}) {
  const preview = useFilePreview(file);
  const [dragging, setDragging] = useState(false);

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    if (dropped && dropped.type.startsWith("image/")) {
      onChange(dropped);
    }
  }

  return (
    <div
      className={`file-picker ${dragging ? "is-dragging" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <label className="field-label">
        {label}
        <input
          type="file"
          accept="image/*"
          onChange={(event) => onChange(event.target.files?.[0] ?? null)}
        />
      </label>
      {preview ? (
        <img className="file-preview" src={preview} alt="選択した画像" />
      ) : (
        <div className="file-placeholder">
          {dragging ? "ここに画像をドロップ" : "画像を選択、またはドラッグ&ドロップ"}
        </div>
      )}
    </div>
  );
}

function useFilePreview(file: File | null): string | null {
  const [preview, setPreview] = useState<string | null>(null);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return;
    }
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  return preview;
}

export function Slider({
  label,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="slider-field">
      <span>
        {label}: <strong>{value}</strong>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}
