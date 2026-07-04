# Architecture

## Detector-before-LLM invariant

`ForensicAgent.analyze_asset` awaits `DetectorCoordinator.detect` and computes a
`FusionResult` before preparing the multimodal payload or invoking
`DeepfakeDFSAgent`. If every detector for a modality fails, fusion raises
`DetectorUnavailableError`; the LLM is never called.

Video detector requests are concurrent. Each detector worker is a separate
process/container because their Torch, Transformers, Lightning and Python
requirements conflict. Workers load their model once during application startup
and serialize GPU inference with a semaphore.

## Evidence fusion

Image uses OmniAID-DINO with threshold `0.68`. Its softmax value is exposed as an
uncalibrated detector score, not a probability claim.

Video retains the calibrated challenge heuristic:

- DFD `<= 0.4145`: real
- DFD `>= 0.5084`: fake
- DFD between thresholds: VideoFACT `>= 0.5105` decides fake
- missing DFD: VideoFACT must be `>= 0.95` to decide fake

There is no default-real path when both detectors fail.

## DFS reasoning

The production DFS topology remains:

1. think and decompose
2. focused visual/temporal subtasks
3. reflection
4. structured synthesis
5. at most one JSON repair call

Detector evidence is typed context rather than text loaded from pre-generated
JSONL. The final response never contains raw chain-of-thought.

## Hybrid guardrail

Fusion owns the default verdict. Medium/high-strength fusion cannot be
overridden. Low-strength fusion can be overridden only when synthesis requests
it, gives a reason, includes grounded visual evidence, and reflection supports
the override.

## Media lifecycle

Uploads are content-sniffed, copied to a UUID workspace under
`MHUD_REQUEST_ROOT`, and deleted in a `finally` block. Workers only accept paths
inside that root. Images are sent to vLLM as base64 data URLs. Videos are sampled
into up to 16 JPEG frames, combining uniform frames and top VideoFACT frames.
