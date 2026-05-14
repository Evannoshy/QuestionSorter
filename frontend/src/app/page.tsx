"use client";

import { useState, useEffect, useRef, useCallback } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8002";

/** Convert the absolute file_path the backend returns into a usable image URL.
 * Backend returns e.g. "uploads/sorted/Quadratic functions/hash_q_1_0.png"
 * Static mount is at /uploads/sorted/ (only sorted images are served, not raw PDFs)
 * So we must map: uploads/sorted/Topic/file.png -> /uploads/sorted/Topic/file.png
 */
function toImageUrl(filePath: string): string {
  // Normalise separators
  const norm = filePath.replace(/\\/g, "/");
  // Find 'uploads/sorted' in the path and keep everything from there
  const marker = "uploads/sorted";
  const idx = norm.indexOf(marker);
  const relative = idx !== -1 ? norm.slice(idx) : norm.replace(/^\/+/, "");
  // Encode each segment individually to handle spaces and special chars
  const encoded = relative
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  return `${API}/${encoded}`;
}

type Crop = {
  label: string;
  file_path: string;
  extracted_text: string;
  sorted_topic: string;
  classification: {
    topic: string;
    confidence: number;
    raw_answer?: string;
    description?: string;
    method?: string;
  };
};

type Results = {
  status: string;
  questions_found: number;
  crops: Crop[];
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusText, setStatusText] = useState("");
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDark, setIsDark] = useState(true);
  const [filter, setFilter] = useState("all");
  const fileInputRef = useRef<HTMLInputElement>(null);

  // ── Simulated progress ────────────────────────────────────────────────────
  useEffect(() => {
    if (!isLoading) return;
    setProgress(0);
    const iv = setInterval(() => {
      setProgress((p) => p + (90 - p) * 0.035);
    }, 700);
    return () => clearInterval(iv);
  }, [isLoading]);

  useEffect(() => {
    if (results) {
      setProgress(100);
      const t = setTimeout(() => setProgress(0), 1800);
      return () => clearTimeout(t);
    }
  }, [results]);

  // ── Drag and drop ─────────────────────────────────────────────────────────
  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    if (!isLoading) setIsDragging(true);
  }, [isLoading]);

  const onDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (isLoading) return;
    const f = e.dataTransfer.files[0];
    if (f) { setFile(f); setResults(null); setError(null); }
  }, [isLoading]);

  const onFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (isLoading) return;
    const f = e.target.files?.[0];
    if (f) { setFile(f); setResults(null); setError(null); }
  }, [isLoading]);

  // ── Reset ─────────────────────────────────────────────────────────────────
  const reset = () => {
    setFile(null); setResults(null); setError(null);
    setProgress(0); setFilter("all"); setStatusText("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  // ── Process ───────────────────────────────────────────────────────────────
  const process = async () => {
    if (!file) return;
    setIsLoading(true);
    setError(null);
    setResults(null);
    setStatusText("Uploading document…");

    try {
      const form = new FormData();
      form.append("file", file);

      const uploadRes = await fetch(`${API}/upload`, { method: "POST", body: form });
      if (!uploadRes.ok) {
        const { detail } = await uploadRes.json().catch(() => ({ detail: "Upload failed." }));
        throw new Error(detail);
      }
      const { filename: serverName } = await uploadRes.json();

      setStatusText("Running OCR + AI classification — this may take a few minutes…");

      const processRes = await fetch(`${API}/process/${serverName}`, { method: "POST" });
      if (!processRes.ok) {
        const { detail } = await processRes.json().catch(() => ({ detail: "Processing failed." }));
        throw new Error(detail);
      }

      const data: Results = await processRes.json();
      setResults(data);
      setStatusText("");
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "An unexpected error occurred.");
      setStatusText("");
    } finally {
      setIsLoading(false);
    }
  };

  // ── Derived ───────────────────────────────────────────────────────────────
  const topics = results ? [...new Set(results.crops.map((c) => c.sorted_topic))] : [];
  const visible = results
    ? filter === "all" ? results.crops : results.crops.filter((c) => c.sorted_topic === filter)
    : [];

  // ── Theme tokens ──────────────────────────────────────────────────────────
  const bg    = isDark ? "bg-[#09090b]" : "bg-[#f9fafb]";
  const text  = isDark ? "text-white" : "text-gray-900";
  const muted = isDark ? "text-gray-400" : "text-gray-500";
  const card  = isDark
    ? "bg-white/[0.035] border-white/[0.08] hover:border-white/20"
    : "bg-white border-gray-200 shadow-sm hover:shadow-md hover:border-indigo-200";
  const dropBg = isDark
    ? "bg-white/[0.025] border-white/[0.07]"
    : "bg-white border-gray-200 shadow-sm";
  const dropActive = isDark
    ? "border-indigo-500 bg-indigo-950/40 scale-[1.01]"
    : "border-indigo-400 bg-indigo-50 scale-[1.01]";

  return (
    <main className={`min-h-screen ${bg} ${text} font-sans antialiased transition-colors duration-300`}>
      <div className="max-w-7xl mx-auto px-5 py-8 space-y-8">

        {/* ── Top bar ── */}
        <header className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 via-purple-400 to-pink-400">
              Exam Scanner AI
            </h1>
            <p className={`text-xs mt-0.5 ${muted}`}>SEAB Additional Mathematics · Syllabus 4049</p>
          </div>
          <button
            onClick={() => setIsDark(!isDark)}
            className={`w-9 h-9 rounded-xl grid place-items-center text-base transition-all ${
              isDark ? "bg-white/10 hover:bg-white/20" : "bg-gray-100 hover:bg-gray-200"
            }`}
            title="Toggle theme"
          >
            {isDark ? "☀️" : "🌙"}
          </button>
        </header>

        {/* ── Upload section (hidden once results are ready) ── */}
        {!results && (
          <div className="space-y-6">
            <div className="text-center py-6 space-y-2">
              <h2 className="text-4xl font-extrabold tracking-tight">Upload Your Exam Paper</h2>
              <p className={`${muted} max-w-lg mx-auto`}>
                Drop a GCE O-Level Additional Mathematics PDF or image. Our local AI will
                extract, classify, and sort every question by syllabus topic.
              </p>
            </div>

            {/* Drop zone */}
            <section
              className={`relative max-w-xl mx-auto rounded-2xl border-2 border-dashed p-14 flex flex-col items-center gap-4 transition-all duration-300 ${dropBg} ${
                isLoading ? "opacity-40 pointer-events-none grayscale" : isDragging ? dropActive : "hover:border-indigo-400/50"
              }`}
              onDragOver={onDragOver}
              onDragLeave={onDragLeave}
              onDrop={onDrop}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.png,.jpg,.jpeg"
                disabled={isLoading}
                className="absolute inset-0 opacity-0 cursor-pointer disabled:cursor-not-allowed"
                onChange={onFileChange}
              />
              <div className="w-14 h-14 rounded-xl bg-gradient-to-tr from-indigo-500 to-purple-500 grid place-items-center shadow-lg shadow-indigo-500/20 pointer-events-none">
                <svg className="w-7 h-7 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                </svg>
              </div>
              <div className="text-center pointer-events-none">
                {file ? (
                  <>
                    <p className="font-semibold text-lg">{file.name}</p>
                    <p className={`text-sm ${muted}`}>{(file.size / 1_048_576).toFixed(2)} MB</p>
                  </>
                ) : (
                  <>
                    <p className="font-semibold text-lg">Drag & drop your exam paper</p>
                    <p className={`text-sm mt-1 ${muted}`}>PDF, PNG or JPG · Max 50 MB</p>
                  </>
                )}
              </div>
            </section>

            {/* Progress bar */}
            {isLoading && (
              <div className="max-w-xl mx-auto space-y-2">
                <div className="flex justify-between text-xs font-medium">
                  <span className={isDark ? "text-indigo-400" : "text-indigo-600"}>{statusText}</span>
                  <span className={muted}>{Math.round(progress)}%</span>
                </div>
                <div className={`h-1.5 rounded-full overflow-hidden ${isDark ? "bg-white/10" : "bg-gray-200"}`}>
                  <div
                    className="h-full bg-gradient-to-r from-indigo-500 via-purple-500 to-pink-500 transition-all duration-700"
                    style={{ width: `${progress}%` }}
                  />
                </div>
              </div>
            )}

            {/* CTA button */}
            <div className="flex justify-center">
              <button
                id="analyze-btn"
                onClick={process}
                disabled={!file || isLoading}
                className={`px-8 py-3 rounded-xl font-semibold transition-all duration-200 ${
                  !file || isLoading
                    ? isDark ? "bg-white/5 text-gray-600 cursor-not-allowed" : "bg-gray-100 text-gray-400 cursor-not-allowed"
                    : "bg-gradient-to-r from-indigo-500 to-purple-600 text-white shadow-lg shadow-indigo-500/25 hover:opacity-90 hover:scale-[1.02]"
                }`}
              >
                {isLoading ? "Processing…" : "Analyze & Sort"}
              </button>
            </div>
          </div>
        )}

        {/* ── Error ── */}
        {error && (
          <div className="max-w-xl mx-auto p-4 rounded-xl bg-red-500/10 border border-red-500/20 text-red-400 text-center text-sm">
            <p>{error}</p>
            <button onClick={reset} className="mt-2 underline opacity-70 hover:opacity-100 text-xs">
              Try again
            </button>
          </div>
        )}

        {/* ── Results ── */}
        {results && (
          <section className="space-y-6">

            {/* Summary bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h2 className="text-2xl font-bold">Sorted Questions</h2>
                <p className={`text-sm mt-0.5 ${muted}`}>
                  {results.questions_found} question{results.questions_found !== 1 ? "s" : ""} from{" "}
                  <span className="font-medium">{file?.name}</span>
                </p>
              </div>
              <div className="flex gap-2">
                <select
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                  className={`px-3 py-2 rounded-lg text-sm border transition-colors ${
                    isDark ? "bg-white/5 border-white/10 text-white" : "bg-white border-gray-200 text-gray-800"
                  }`}
                >
                  <option value="all">All topics ({results.crops.length})</option>
                  {topics.map((t) => (
                    <option key={t} value={t}>
                      {t} ({results.crops.filter((c) => c.sorted_topic === t).length})
                    </option>
                  ))}
                </select>
                <button
                  onClick={reset}
                  className={`px-4 py-2 rounded-lg text-sm font-semibold border transition-all ${
                    isDark ? "border-white/10 hover:bg-white/10" : "border-gray-200 hover:bg-gray-100"
                  }`}
                >
                  ✨ New Scan
                </button>
              </div>
            </div>

            {/* Topic pills */}
            <div className="flex flex-wrap gap-2">
              {topics.map((t) => {
                const count = results.crops.filter((c) => c.sorted_topic === t).length;
                const active = filter === t;
                return (
                  <button
                    key={t}
                    onClick={() => setFilter(active ? "all" : t)}
                    className={`px-3 py-1 rounded-full text-xs font-semibold border transition-all ${
                      active
                        ? "bg-indigo-500 border-indigo-500 text-white"
                        : isDark
                          ? "bg-white/5 border-white/10 text-gray-300 hover:bg-white/10"
                          : "bg-gray-100 border-gray-200 text-gray-600 hover:bg-indigo-50 hover:border-indigo-200"
                    }`}
                  >
                    {t} · {count}
                  </button>
                );
              })}
            </div>

            {/* Zero results message */}
            {visible.length === 0 && (
              <p className={`py-16 text-center ${muted}`}>No questions match the selected filter.</p>
            )}

            {/* Masonry grid */}
            <div className="columns-1 sm:columns-2 lg:columns-3 gap-5 space-y-5">
              {visible.map((crop, i) => (
                <div
                  key={i}
                  className={`break-inside-avoid rounded-xl border overflow-hidden transition-all duration-200 group ${card}`}
                >
                  {/* Image */}
                  <div className={`${isDark ? "bg-white/5" : "bg-gray-50"} p-1`}>
                    <img
                      src={toImageUrl(crop.file_path)}
                      alt={`Question ${crop.label}`}
                      loading="lazy"
                      className="w-full h-auto rounded-lg bg-white object-contain"
                      onError={(e) => {
                        (e.target as HTMLImageElement).style.display = "none";
                      }}
                    />
                  </div>
                  {/* Meta */}
                  <div className="p-4 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className={`text-xs font-bold px-2 py-1 rounded-md ${
                        isDark ? "bg-indigo-500/15 text-indigo-300" : "bg-indigo-50 text-indigo-600"
                      }`}>
                        {crop.sorted_topic}
                      </span>
                      <span className={`text-[11px] font-mono ${muted}`}>Q{crop.label}</span>
                    </div>
                    {crop.classification?.description && (
                      <p className={`text-[11px] leading-relaxed ${muted}`}>
                        {crop.classification.description}
                      </p>
                    )}
                    {crop.classification?.raw_answer && (
                      <details>
                        <summary className={`text-[11px] cursor-pointer select-none ${muted} hover:opacity-80`}>
                          AI reasoning
                        </summary>
                        <p className={`mt-1 text-[11px] font-mono p-2 rounded border ${
                          isDark ? "bg-black/30 border-white/5 text-gray-500" : "bg-gray-50 border-gray-100 text-gray-400"
                        }`}>
                          {crop.classification.raw_answer}
                        </p>
                      </details>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

      </div>
    </main>
  );
}
