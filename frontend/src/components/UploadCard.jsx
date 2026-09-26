import { UploadCloud, Loader2, RefreshCcw, WandSparkles } from "lucide-react";
import { motion } from "framer-motion";

const ACCEPT_TYPES = "video/mp4,video/quicktime,video/x-msvideo,video/x-matroska";

export default function UploadCard({ file, previewUrl, loading, onFileChange, onPredict, onTryAnother }) {
  const onDrop = (event) => {
    event.preventDefault();
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) onFileChange(dropped);
  };

  const onDragOver = (event) => event.preventDefault();

  const onInput = (event) => {
    const selected = event.target.files?.[0];
    if (selected) onFileChange(selected);
  };

  return (
    <div className="card">
      <h2>Upload Video</h2>
      <p className="muted">Drag and drop or select a walking video for gait analysis.</p>

      <label className="dropzone" onDrop={onDrop} onDragOver={onDragOver}>
        <input type="file" accept={ACCEPT_TYPES} onChange={onInput} />
        <UploadCloud size={34} />
        <span>{file ? "Video selected. You can replace it." : "Drop video here or click to browse."}</span>
      </label>

      {file && (
        <div className="file-pill">
          <strong>{file.name}</strong>
          <span>{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
        </div>
      )}

      {previewUrl && (
        <motion.video
          className="video-preview"
          controls
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          src={previewUrl}
        />
      )}

      <div className="action-row">
        <button className="btn btn-primary" onClick={onPredict} disabled={loading || !file}>
          {loading ? <Loader2 className="spin" size={16} /> : <WandSparkles size={16} />}
          {loading ? "Predicting..." : "Predict"}
        </button>
        <button className="btn btn-secondary" onClick={onTryAnother} disabled={loading}>
          <RefreshCcw size={16} />
          Try Another Video
        </button>
      </div>
    </div>
  );
}
