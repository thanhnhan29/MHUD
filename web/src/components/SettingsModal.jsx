import React from 'react';
import { useConfigStore } from '../store/useConfigStore';

export default function SettingsModal({ isOpen, onClose }) {

  const { 
    apiKey, setApiKey, 
    llmEndpoint, setLlmEndpoint,
    useOmniaid, toggleOmniaid,
    useDfd, toggleDfd,
    useVideofact, toggleVideofact
  } = useConfigStore();

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4 animate-in fade-in duration-200">
      <div className="bg-slate-900 border border-slate-700 rounded-xl shadow-2xl w-full max-w-md overflow-hidden">
        
        {/* Header Modal */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-slate-800/30">
          <h2 className="text-lg font-bold text-slate-200 tracking-wide">System Settings</h2>
          <button onClick={onClose} className="text-slate-400 hover:text-white transition-colors">
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" /></svg>
          </button>
        </div>

        {/* Body Modal */}
        <div className="p-6 space-y-6">
          
          {/* Section: API & Connection */}
          <div className="space-y-4">
            <h3 className="text-xs font-bold text-slate-500 uppercase tracking-widest">Connection</h3>
            
            <div>
              <label className="block text-sm text-slate-400 mb-1">MHUD API Key</label>
              <input 
                type="password" 
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Enter API Key..."
                className="w-full bg-slate-950 border border-slate-700 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-cyan-500 transition-colors placeholder:text-slate-700"
              />
            </div>

            <div>
              <label className="block text-sm text-slate-400 mb-1">LLM Base URL</label>
              <input 
                type="text" 
                value={llmEndpoint}
                onChange={(e) => setLlmEndpoint(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-cyan-500 transition-colors"
              />
            </div>
          </div>

          <div className="h-px bg-slate-800 w-full"></div>

          {/* Section: Detectors */}
          <div className="space-y-4">
            <h3 className="text-xs font-bold text-slate-500 uppercase tracking-widest">Active Detectors</h3>
            
            <div className="flex items-center justify-between">
              <div>
                <span className="block text-slate-200 text-sm font-medium">OmniAID (Image)</span>
                <span className="text-xs text-slate-500">Dino v1 Image anomaly detection</span>
              </div>
              <button onClick={toggleOmniaid} className={`w-11 h-6 rounded-full transition-colors relative ${useOmniaid ? 'bg-cyan-500' : 'bg-slate-700'}`}>
                <div className={`w-4 h-4 bg-white rounded-full absolute top-1 transition-all ${useOmniaid ? 'left-6' : 'left-1'}`}></div>
              </button>
            </div>

            <div className="flex items-center justify-between">
              <div>
                <span className="block text-slate-200 text-sm font-medium">DFD-FCG (Video)</span>
                <span className="text-xs text-slate-500">Spatial manipulation features</span>
              </div>
              <button onClick={toggleDfd} className={`w-11 h-6 rounded-full transition-colors relative ${useDfd ? 'bg-cyan-500' : 'bg-slate-700'}`}>
                <div className={`w-4 h-4 bg-white rounded-full absolute top-1 transition-all ${useDfd ? 'left-6' : 'left-1'}`}></div>
              </button>
            </div>

            <div className="flex items-center justify-between">
              <div>
                <span className="block text-slate-200 text-sm font-medium">VideoFACT (Video)</span>
                <span className="text-xs text-slate-500">Temporal inconsistency tracking</span>
              </div>
              <button onClick={toggleVideofact} className={`w-11 h-6 rounded-full transition-colors relative ${useVideofact ? 'bg-cyan-500' : 'bg-slate-700'}`}>
                <div className={`w-4 h-4 bg-white rounded-full absolute top-1 transition-all ${useVideofact ? 'left-6' : 'left-1'}`}></div>
              </button>
            </div>
          </div>

        </div>

        {/* Footer Modal */}
        <div className="px-6 py-4 bg-slate-900 border-t border-slate-800 flex justify-end">
          <button onClick={onClose} className="px-4 py-2 bg-cyan-600 hover:bg-cyan-500 text-white rounded font-medium transition-colors text-sm">
            Save & Close
          </button>
        </div>

      </div>
    </div>
  );
}