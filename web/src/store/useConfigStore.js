import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export const useConfigStore = create(
  persist(
    (set) => ({ 
      apiKey: '',
      llmEndpoint: 'http://127.0.0.1:22002/v1', 
      useOmniaid: true,    // image
      useDfd: true,        // video
      useVideofact: true,  // video

   
      setApiKey: (key) => set({ apiKey: key }),
      setLlmEndpoint: (url) => set({ llmEndpoint: url }),
      toggleOmniaid: () => set((state) => ({ useOmniaid: !state.useOmniaid })),
      toggleDfd: () => set((state) => ({ useDfd: !state.useDfd })),
      toggleVideofact: () => set((state) => ({ useVideofact: !state.useVideofact })),
    }),
    {
      name: 'mhud-config', 
    }
  )
);