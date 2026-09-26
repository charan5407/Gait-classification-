import { AlertTriangle, CheckCircle2, BarChart3, Video } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

function formatChartData(probabilities = {}) {
  return Object.entries(probabilities).map(([name, value]) => ({
    name,
    probability: Number((value * 100).toFixed(2))
  }));
}

export default function ResultCard({ result, loading, error, previewUrl }) {
  const chartData = formatChartData(result?.all_probabilities);
  const confidencePct = Number(((result?.confidence || 0) * 100).toFixed(2));
  const confidenceClass =
    confidencePct >= 80 ? "confidence-good" : confidencePct >= 50 ? "confidence-medium" : "confidence-low";

  return (
    <div className="card">
      <h2>Results</h2>
      <p className="muted">Model prediction, confidence, and class probability distribution.</p>

      {loading && (
        <div className="status status-info">
          <BarChart3 size={18} />
          Processing uploaded video. Please wait...
        </div>
      )}

      {error && (
        <div className="status status-error">
          <AlertTriangle size={18} />
          {error}
        </div>
      )}

      {result && !loading && (
        <>
          <div className="status status-success">
            <CheckCircle2 size={18} />
            Prediction completed
          </div>

          <div className="result-hero">
            <span className="label">Predicted Class</span>
            <strong>{result.prediction}</strong>
            <span className={`confidence ${confidenceClass}`}>{confidencePct}% confidence</span>
            {result.low_confidence && (
              <span className="low-confidence-warning">Low confidence prediction — try another video.</span>
            )}
          </div>

          <div className="chart-box">
            <h3>Probability Distribution</h3>
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis unit="%" />
                <Tooltip formatter={(value) => `${value}%`} />
                <Bar dataKey="probability" fill="url(#barGradient)" radius={[8, 8, 0, 0]} />
                <defs>
                  <linearGradient id="barGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#7c3aed" />
                    <stop offset="100%" stopColor="#2563eb" />
                  </linearGradient>
                </defs>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="video-grid">
            {previewUrl && (
              <div>
                <h3><Video size={16} /> Uploaded Video</h3>
                <video className="video-preview" controls src={previewUrl} />
              </div>
            )}

            {result.skeleton_video_url && (
              <div>
                <h3><Video size={16} /> Processed Skeleton Video</h3>
                <video className="video-preview" controls src={result.skeleton_video_url} />
                <a className="download-link" href={result.skeleton_video_url} download>
                  Download processed skeleton video
                </a>
              </div>
            )}
            {!result.skeleton_video_url && (
              <div className="status status-info">
                <AlertTriangle size={18} />
                Processed skeleton video is not available for this prediction.
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
