# Deployment Guide 🚀

Your application is too large for AWS Lambda/Vercel Serverless (5GB vs 500MB limit). Follow this guide to host it correctly.

## 1. Frontend (Vercel)
The `vercel.json` in the root is already configured to deploy the Next.js app.
- **Environment Variable**: In Vercel, set `NEXT_PUBLIC_API_URL` to your production backend URL (e.g., `https://your-backend.railway.app`).

## 2. Backend (Railway / Render / DigitalOcean)
Use the included `Dockerfile` to deploy the backend. These providers support large images and the necessary system tools (Tesseract/Poppler).

### Steps for [Railway.app](https://railway.app) (Recommended):
1. Create a new project from your GitHub repo.
2. Railway will detect the `Dockerfile` and start the build.
3. In the **Variables** tab, ensure you have enough RAM (at least 4GB recommended for the Vision Model).
4. Railway will provide a public URL (e.g., `https://xxx.up.railway.app`).

## 3. Local Hosting (Alternative)
If you just want to show the app to someone without cloud costs:
1. Run `ngrok http 8002`.
2. Set `NEXT_PUBLIC_API_URL` in your frontend to the ngrok URL.
3. Deploy frontend to Vercel.

---

## Technical Notes
- **Dependencies**: The `Dockerfile` installs `tesseract-ocr` and `poppler-utils` automatically.
- **Model Storage**: The first time the backend runs, it will download `moondream2` (~1.6GB). Ensure your host has at least 5GB of ephemeral disk space.
- **CPU vs GPU**: If your host doesn't have a GPU, the AI classification will take ~30-60 seconds per question.
