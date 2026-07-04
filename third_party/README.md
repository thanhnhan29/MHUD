# Third-party detector sources

MHUD does not vendor detector repositories or model weights. Run
`python scripts/bootstrap_backends.py` to clone the commits pinned in
`manifest.yaml` into `.third_party/src`, then place weights under `MHUD_MODEL_DIR`.

- OmniAID is described upstream as MIT licensed.
- VideoFACT is CC BY-NC 4.0 and is restricted to non-commercial use.
- No explicit DFD-FCG license was found in the inspected checkout. Do not publish
  a prebuilt image or redistribute its source/weights until permission is verified.

The bootstrap command refuses to reset a dirty checkout. It applies local patches
only when they have not already been applied.
