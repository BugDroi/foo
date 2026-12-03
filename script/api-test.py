#!/usr/bin/env python3
"""Gemini API connectivity test / interactive chat."""

from __future__ import annotations

import sys

from config import get_api_key, get_model, make_client


def main() -> int:
    if not get_api_key():
        print("GEMINI_API_KEY が設定されていません。")
        print("リポジトリ直下の .env に GEMINI_API_KEY=... を追加してください。")
        print("例: cp .env.example .env")
        return 1

    model = get_model()
    client = make_client(timeout=60.0)
    print(f"Gemini API: {model}")
    print("==========================================")

    messages = [
        {
            "role": "system",
            "content": "あなたは親切で優秀なAIアシスタントです。日本語で短く分かりやすく答えてください。",
        }
    ]

    # コマンドライン引数があれば1回だけ応答し、無ければ対話モード。
    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.7
            )
            print(response.choices[0].message.content)
            return 0
        except Exception as exc:
            print(f"[エラー] {exc}")
            return 1

    print("💬 Chat Start! (『exit』または『quit』で終了)")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n対話を終了します。")
            break
        if user_input.lower() in {"exit", "quit", "終了"}:
            print("対話を終了します。")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.7
            )
            answer = response.choices[0].message.content or ""
            print(f"AI: {answer}")
            messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            print(f"\n[エラーが発生しました]: {exc}")
            messages.pop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
