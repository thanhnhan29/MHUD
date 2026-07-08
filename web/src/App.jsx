import React, { useState } from 'react';
import SettingsModal from './components/SettingsModal';
import { analyzeMedia } from './services/api';

export default function App() {
  // --- 1. STATE QUẢN LÝ UI ---
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  
  // --- 2. STATE QUẢN LÝ QUÁ TRÌNH PHÂN TÍCH ---
  const [status, setStatus] = useState('idle'); // 'idle' | 'loading' | 'success' | 'error'
  const [result, setResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');

  // --- Thêm state mới: previewUrl và showTrace ---
  const [previewUrl, setPreviewUrl] = useState(null);
  const [showTrace, setShowTrace] = useState(false);

  // --- 3. HÀM XỬ LÝ KHI CHỌN FILE ---
  const handleFileSelect = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    // 1. Tạo preview ngay lập tức
    setPreviewUrl(URL.createObjectURL(file)); 

    // Chuyển sang trạng thái chờ
    setStatus('loading');
    setErrorMsg('');
    setResult(null);
    setShowTrace(false); // Reset lại trạng thái trace mỗi lần chọn file mới

    try {
      // Gọi API sang Backend Python
      const data = await analyzeMedia(file);
      setResult(data);
      setStatus('success');
    } catch (err) {
      setErrorMsg(err.message);
      setStatus('error');
    } finally {
      // Reset input file để có thể click chọn lại đúng file đó nếu cần
      event.target.value = '';
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200 font-sans selection:bg-cyan-500/30">
      
      {/* GẮN MODAL CẤU HÌNH */}
      <SettingsModal 
        isOpen={isSettingsOpen} 
        onClose={() => setIsSettingsOpen(false)} 
      />

      {/* HEADER */}
      <header className="sticky top-0 z-40 bg-slate-950/80 backdrop-blur-md border-b border-slate-800">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
              </svg>
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-widest text-slate-100 uppercase"></h1>
              <p className="text-xs text-slate-500 font-medium tracking-wider">Deepfake Forensic Engine</p>
            </div>
          </div>
          
          <button 
            onClick={() => setIsSettingsOpen(true)}
            className="flex items-center gap-2 px-4 py-2 bg-slate-900 border border-slate-700 rounded-md hover:bg-slate-800 hover:border-slate-500 transition-all text-sm font-medium text-slate-300"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
            Settings
          </button>
        </div>
      </header>

      {/* KHÔNG GIAN LÀM VIỆC CHÍNH */}
      <main className="max-w-4xl mx-auto px-6 py-12 flex flex-col gap-8">
        
        {/* HIỂN THỊ PREVIEW FILE ĐÃ CHỌN */}
        {previewUrl && (
          <div className="w-full flex justify-center mb-8">
            <img src={previewUrl} alt="Preview" className="max-h-64 rounded-lg border border-slate-700 shadow-2xl object-contain" />
          </div>
        )}

        {/* VÙNG UPLOAD CHUẨN MỰC (Ẩn khi có kết quả) */}
        {status !== 'success' && (
          <div className="w-full">
            <input 
              id="media-upload"
              type="file" 
              className="hidden" 
              accept="video/mp4, image/jpeg, image/png"
              onChange={handleFileSelect}
              disabled={status === 'loading'}
            />
            
            <label 
              htmlFor="media-upload"
              className={`block w-full border-2 border-dashed rounded-xl p-16 flex flex-col items-center justify-center text-center transition-all duration-300 shadow-lg ${
                status === 'loading' 
                  ? 'border-cyan-500/50 bg-slate-800/80 cursor-wait' 
                  : 'border-slate-700 bg-slate-900/40 hover:bg-slate-800/60 hover:border-cyan-500/50 cursor-pointer'
              }`}
            >
              {status === 'loading' ? (
                // ĐANG XỬ LÝ (SPINNER)
                <div className="flex flex-col items-center">
                  <div className="w-12 h-12 border-4 border-slate-700 border-t-cyan-500 rounded-full animate-spin mb-4"></div>
                  <h3 className="text-xl font-semibold text-cyan-400 tracking-wide animate-pulse">Analyzing Media...</h3>
                  <p className="text-slate-500 text-sm mt-2">Running Detectors & LLM Deep Reasoning</p>
                </div>
              ) : (
                // TRẠNG THÁI RẢNH
                <div className="flex flex-col items-center pointer-events-none">
                  <div className="p-4 bg-slate-950 border border-slate-800 rounded-full mb-4 transition-all duration-300">
                    <svg className="w-8 h-8 text-cyan-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                    </svg>
                  </div>
                  <h3 className="text-xl font-semibold text-slate-200 mb-2 tracking-wide">Upload Media for Inspection</h3>
                  <p className="text-slate-500 text-sm">Click to browse. Supports MP4, JPG, PNG (Max 200MB)</p>
                </div>
              )}
            </label>
          </div>
        )}

        {/* THÔNG BÁO LỖI (Nếu gọi API thất bại) */}
        {status === 'error' && (
          <div className="bg-red-950/40 border border-red-500/30 text-red-400 p-4 rounded-lg flex items-center gap-3">
            <svg className="w-6 h-6 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <p>{errorMsg}</p>
          </div>
        )}

        {/* BẢNG KẾT QUẢ TỪ LLM (Chỉ hiện khi phân tích thành công) */}
        {status === 'success' && result && (
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-2xl animate-in slide-in-from-bottom-4 duration-500">
            
            <div className="flex items-center justify-between p-6 border-b border-slate-800 bg-slate-900/50">
              <div>
                <p className="text-xs font-bold text-slate-500 tracking-[0.2em] uppercase mb-2">Analysis Verdict</p>
                <div className={`inline-flex items-center px-4 py-1.5 rounded-md border text-2xl font-black uppercase tracking-widest ${
                  result.verdict === 'fake' 
                    ? 'bg-red-950/50 border-red-500/30 text-red-500 shadow-[0_0_15px_rgba(239,68,68,0.15)]'
                    : 'bg-emerald-950/50 border-emerald-500/30 text-emerald-500 shadow-[0_0_15px_rgba(16,185,129,0.15)]'
                }`}>
                  {result.verdict}
                </div>
              </div>
              
              <div className="text-right flex flex-col items-end">
                <span className="block text-xs font-bold text-slate-500 tracking-wider uppercase mb-1">Evidence Strength</span>
                <span className="inline-flex items-center gap-1.5 text-slate-200 font-semibold bg-slate-800 px-3 py-1 rounded border border-slate-700 uppercase">
                  <div className={`w-2 h-2 rounded-full ${result.evidence_strength === 'high' ? 'bg-red-500 animate-pulse' : result.evidence_strength === 'medium' ? 'bg-yellow-500' : 'bg-emerald-500'}`}></div>
                  {result.evidence_strength}
                </span>
                
                <button onClick={() => {
                  setStatus('idle');
                  setPreviewUrl(null); // Xóa preview khi ấn Analyze another file
                  setShowTrace(false);
                }} className="mt-3 text-xs text-cyan-500 hover:text-cyan-400 transition-colors underline underline-offset-4">
                  Analyze another file
                </button>
              </div>
            </div>

            <div className="p-8">
              <p className="text-slate-300 leading-relaxed text-lg mb-8 font-light border-l-2 border-slate-700 pl-4 whitespace-pre-line">
                {result.explanation}
              </p>

              {result.artifacts && result.artifacts.length > 0 && (
                <div className="space-y-4 mb-6">
                  <h3 className="text-xs font-bold text-slate-500 tracking-[0.1em] uppercase border-b border-slate-800 pb-2">Forensic Artifacts Detected</h3>
                  
                  {result.artifacts.map((artifact, index) => (
                    <div key={index} className="bg-slate-950 border border-slate-800/60 p-4 rounded-lg flex items-start gap-4 hover:border-slate-700 transition-colors">
                      <div className="mt-0.5 bg-slate-800/50 border border-slate-700/50 p-2 rounded text-cyan-400">
                        <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                      </div>
                      <div>
                        <h4 className="text-slate-200 font-medium capitalize">{artifact.name}</h4>
                        <p className="text-sm text-slate-400 mt-1">{artifact.evidence}</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Nút Xem quy trình */}
              <button 
                onClick={() => setShowTrace(!showTrace)}
                className="text-sm font-medium text-cyan-400 hover:text-cyan-300 hover:underline transition-colors"
              >
                {showTrace ? "Hide Reasoning Trace" : "View Reasoning Trace"}
              </button>

              {/* Nội dung quy trình (Trace) */}
              {showTrace && (
                <div className="mt-4 p-4 bg-slate-950 border border-slate-700 rounded-lg text-sm text-slate-400 shadow-inner">
                  <p>AI Reasoning Stages: {result.llm?.stages || 'N/A'} completed.</p>
                  {/* Ở đây sau này bạn có thể render chi tiết từng bước suy nghĩ */}
                </div>
              )}

            </div>
            
            <div className="bg-slate-950 border-t border-slate-800 px-8 py-3 flex items-center justify-between text-[11px] font-mono text-slate-500 uppercase tracking-wider">
              <span className="flex gap-4">
                <span>Latency: <span className="text-slate-400">{result.timings?.total_ms ? (result.timings.total_ms / 1000).toFixed(2) : '?'}s</span></span>
                <span>Model: <span className="text-slate-400">{result.llm?.model || 'Unknown'}</span></span>
              </span>
              <span>Method: <span className="text-cyan-600/70">{result.fusion?.method || 'N/A'}</span></span>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}