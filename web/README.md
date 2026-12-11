# SC Scanner React UI

React + TypeScript frontend for the SC scanner. The Python evaluation logic stays in
`script/` and is exposed by the FastAPI app in `webapi/`.

## Setup

```bash
# from the repository root
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...

# install Python deps into venv (from installer/requirements.lock)
./installer/install.sh

# install frontend deps
cd web
npm install
```

## Development

Run the API and the Vite dev server in separate terminals:

```bash
# terminal 1 (repository root)
./run-web.sh

# terminal 2
cd web
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` to `http://127.0.0.1:8000`.

## Production

```bash
cd web
npm run build
cd ..
./run-web.sh
```

Open <http://127.0.0.1:8000>. The API serves `web/dist`.

The Gradio UI is still available through `./run.sh`.
