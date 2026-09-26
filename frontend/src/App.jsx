import { useMemo, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { motion } from "framer-motion";
import UploadCard from "./components/UploadCard";
import ResultCard from "./components/ResultCard";
import { predictVideo } from "./services/api";

const DEFAULT_MESSAGE = "Upload a walking video to detect abnormalities";

export default function App() {
  const [isDark, setIsDark] = useState(false);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const themeClass = isDark ? "theme-dark" : "theme-light";

  const subtitle = useMemo(() => {
    if (loading) return "Analyzing sequence windows for stable gait prediction...";
    if (error) return error;
    if (result) return "Prediction completed successfully.";
    return DEFAULT_MESSAGE;
  }, [loading, error, result]);

  const handleFileChange = (uploadedFile) => {
    setError("");
    setResult(null);
    setFile(uploadedFile);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(uploadedFile ? URL.createObjectURL(uploadedFile) : "");
  };

  const handlePredict = async () => {
    if (!file) {
      setError("Please upload a valid video file first.");
      return;
    }

    setLoading(true);
    setError("");
    try {
      const response = await predictVideo(file);
      setResult(response);
    } catch (err) {
      const message = err?.response?.data?.detail || err?.message || "Prediction failed.";
      setError(typeof message === "string" ? message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  const resetFlow = () => {
    setFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl("");
    setResult(null);
    setError("");
    setLoading(false);
  };

  return (
    <div className={`app-shell ${themeClass}`}>
      <div className="gradient-bg" />
      <main className="container">
        <header className="topbar">
          <div>
            <h1>AI Gait Analysis System</h1>
            <p>{subtitle}</p>
            {loading && <p className="processing-text">Processing video...</p>}
          </div>
          <button className="icon-btn" onClick={() => setIsDark((v) => !v)} aria-label="Toggle theme">
            {isDark ? <Sun size={18} /> : <Moon size={18} />}
          </button>
        </header>

        <motion.section
          className="grid"
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45 }}
        >
          <UploadCard
            file={file}
            previewUrl={previewUrl}
            loading={loading}
            onFileChange={handleFileChange}
            onPredict={handlePredict}
            onTryAnother={resetFlow}
          />

          <ResultCard
            result={result}
            loading={loading}
            error={error}
            previewUrl={previewUrl}
          />
        </motion.section>
      </main>
    </div>
  );
}
