import { useConfigStore } from '../store/useConfigStore';

const BASE_URL = 'http://localhost:8080'; 

export const analyzeMedia = async (file) => {
  const { apiKey, useOmniaid, useDfd, useVideofact } = useConfigStore.getState();

  const formData = new FormData();
  formData.append('file', file);
  
  // Đóng gói trạng thái của các công tắc gửi kèm theo file
  formData.append('use_omniaid', useOmniaid);
  formData.append('use_dfd', useDfd);
  formData.append('use_videofact', useVideofact);

  const headers = {};
  if (apiKey) {
    headers['Authorization'] = `Bearer ${apiKey}`;
  }

  try {
    const response = await fetch(`${BASE_URL}/v1/analyze`, {
      method: 'POST',
      headers,
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `Lỗi máy chủ (Mã: ${response.status})`);
    }

    return await response.json(); 
  } catch (error) {
    throw new Error(error.message || 'Không thể kết nối tới máy chủ MHUD.');
  }
};

// import { useConfigStore } from '../store/useConfigStore';

// export const analyzeMedia = async (file) => {
//   // Fetch configuration from Zustand (Even for mock data, we still log it to confirm UI has fetched it)
//   const { apiKey, useDfd, useVideofact } = useConfigStore.getState();
//   console.log("File received:", file.name);
//   console.log("Current configuration:", { apiKey, useDfd, useVideofact });

//   // 1. SIMULATE NETWORK LATENCY (Loading Spinner spins for 2.5 seconds)
//   await new Promise(resolve => setTimeout(resolve, 2500));

//   // 2. RETURN MOCK DATA (100% compliant with Backend Pydantic schema)
//   return {
//     request_id: "mock-turtle-detection-12345",
//     modality: "image",
//     verdict: "verified",
//     evidence_strength: "high",
//     explanation: "Computer vision analysis, utilizing the AquaCoreDFS agent, successfully identified and classified the marine subject. Distinct scute patterns show vertebral and costal geometries that are highly consistent with reference databases for this species. Behavioral analysis of the upward gaze suggests surface-level monitoring or preparation for breathing, which is natural behavior. Fusion of identification metrics and behavioral context strengthens this classification.",
//     artifacts: [
//       {
//         name: "Carapace Pattern Match",
//         evidence: "Verification of distinct vertebral and costal scute geometry to reference database.",
//         location: "Main body region (coordinates: [200, 300])",
//         timestamps: [0.0]
//       },
//       {
//         name: "Upward Ocular Orientation",
//         evidence: "Analysis of eye positioning confirms a clear upward gaze toward the surface.",
//         location: "Head and ocular region (coordinates: [150, 400])",
//         timestamps: [0.0]
//           },
//           {
//         name: "Head Scale Structure",
//         evidence: "Detailed analysis of prefrontal scale structure matches Green Sea Turtle taxonomy.",
//         location: "Head scale region",
//         timestamps: [0.0]
//           }
//     ],
//     fusion: {
//       label: "confirmed",
//       method: "marine_id_multi_factor_fusion_v3",
//       evidence_strength: "high"
//     },
//     llm: {
//       model: "OceanLLM-4B",
//       stages: 4
//     },
//     timings: {
//       total_ms: 3895.21
//     }
//   };
// };