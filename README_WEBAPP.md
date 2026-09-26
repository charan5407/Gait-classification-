# AI Gait Analysis Web App

This project now includes:

- `app.py` (FastAPI app entrypoint)
- `backend/main.py` (FastAPI prediction API)
- `frontend/` (React + Vite UI)
- `preprocessing.py` (sequence + augmentation pipeline)
- `feature_engineering.py` (angles/distances/velocity features)

## 1) Prepare model artifacts

Ensure these files exist in project root:

- `gait_lstm_model.h5`
- `label_encoder.pkl`

If missing, train first:

```bat
python train.py --dataset_dir "D:\gait_classification"
```

## 2) Run backend

From project root in active venv:

```bat
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Health check:

- http://localhost:8000/health

Predict endpoint:

- `POST http://localhost:8000/predict`
- form-data key: `video` (file)

## 3) Run frontend

Open another terminal:

```bat
cd frontend
npm install
npm run dev
```

Then open:

- http://localhost:5173

## 4) Features included

- Drag and drop upload
- Video preview
- Predict button with loading spinner
- Big prediction result + confidence
- Probability bar chart (Recharts)
- Optional processed skeleton video view
- Error handling for invalid files or low-detection videos
- Dark mode toggle
- Try Another Video reset flow

## Notes

- Frontend calls `http://localhost:8000/predict`.
- CORS is enabled in backend for local development.
- Skeleton video is served at `/outputs/...` when generation succeeds, and UI supports download.
