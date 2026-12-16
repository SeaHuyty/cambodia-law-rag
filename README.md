
## Web UI (Vue + Vite, in `app/web`)

First time, and after UI changes (needs Node.js):

    cd app/web
    npm install
    npm run build

Then, from the project root, run the server and open http://127.0.0.1:8000:

    venv\Scripts\python.exe -m uvicorn app.main:app

While editing the UI, keep the server running and also run `npm run dev` in `app/web` (live reload at http://localhost:5173).
