import axios from "axios";

const ENV_API_BASE = import.meta.env.VITE_API_BASE;
const API_BASE_CANDIDATES = ENV_API_BASE
  ? [ENV_API_BASE]
  : ["http://127.0.0.1:8000", "http://127.0.0.1:8001"];

function withApiBase(url, apiBase) {
  if (!url) return null;
  if (url.startsWith("http://") || url.startsWith("https://")) return url;
  return `${apiBase}${url}`;
}

export async function predictVideo(file) {
  const form = new FormData();
  form.append("video", file);

  let lastError = null;
  for (const apiBase of API_BASE_CANDIDATES) {
    try {
      const { data } = await axios.post(`${apiBase}/predict?include_skeleton=true`, form, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 120000
      });
      return {
        ...data,
        skeleton_video_url: withApiBase(data?.skeleton_video_url || data?.video_url, apiBase),
        video_url: withApiBase(data?.video_url || data?.skeleton_video_url, apiBase)
      };
    } catch (err) {
      const responseDetail = err?.response?.data?.detail;
      // API reached but prediction failed: return meaningful backend detail immediately.
      if (err?.response) {
        if (responseDetail) {
          throw new Error(typeof responseDetail === "string" ? responseDetail : "Prediction failed.");
        }
        throw err;
      }
      lastError = err;
    }
  }

  const tried = API_BASE_CANDIDATES.join(", ");
  throw new Error(`Cannot reach backend at any configured address: ${tried}.`);
}
