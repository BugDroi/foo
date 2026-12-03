"""Run the FastAPI backend with ``python -m webapi``."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "webapi.app:app",
        host=os.environ.get("WEBUI_HOST", "127.0.0.1"),
        port=int(os.environ.get("WEBUI_PORT", "8000")),
        reload=os.environ.get("WEBUI_RELOAD") == "1",
    )


if __name__ == "__main__":
    main()
