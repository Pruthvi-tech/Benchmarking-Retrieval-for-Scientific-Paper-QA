# ResearchQA — Scientific Retrieval Benchmarking Frontend

Interactive React + Vite + TypeScript dashboard for the **Benchmarking Retrieval for Scientific-Paper QA** system (Step 6.2).

## Tech Stack
- React 18 + TypeScript + Vite
- Tailwind CSS + Lucide React
- Recharts
- React Router v6

## Environment Setup

Copy `.env.example` to `.env` (already pre-configured for local development):

```env
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

## Windows PowerShell Commands

From `E:\Major project\frontend`:

1. **Install dependencies:**
   ```powershell
   npm.cmd install
   ```
2. **Start development server (`http://127.0.0.1:5173`):**
   ```powershell
   npm.cmd run dev
   ```
3. **Run TypeScript type check:**
   ```powershell
   npm.cmd run typecheck
   ```
4. **Run frontend tests (Vitest):**
   ```powershell
   npm.cmd run test
   ```
5. **Production build (`dist/`):**
   ```powershell
   npm.cmd run build
   ```

## Connecting to FastAPI Backend

Start the FastAPI server from `E:\Major project` first:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:5173` in your browser. All analytics load from saved research artifacts without triggering Gemini API calls or bulk experiments.
