# API contract

## Analyze

`POST /v1/analyze` accepts exactly one multipart field named `file` and waits for
the complete detector and DFS pipeline.

Successful responses include:

- final `verdict`: `real` or `fake`
- `evidence_strength`: `low`, `medium`, or `high`
- evidence-grounded explanation and artifact findings
- normalized detector results and fusion diagnostics
- vLLM model/stage metadata and timings
- degradation or guardrail warnings

HTTP errors:

- `401`: optional API key is configured and invalid/missing
- `422`: unsupported media, invalid content, size or duration violation
- `502`: no usable detector evidence or invalid structured vLLM response
- `504`: total synchronous request timeout

## Authentication

Set `MHUD_API_KEY` to require a bearer token. Authentication is disabled only
when the variable is empty. This is suitable for trusted self-host deployments,
not a public Internet service.

## Model readiness

`GET /v1/models` returns worker versions, modality, license and readiness.
`GET /health/ready` returns 200 only when vLLM and every configured worker are
ready; otherwise it returns 503 with component details.

## Stability

The Pydantic models in `mhud.core.schemas` are the canonical Python and HTTP
contract. Legacy challenge JSONL formats are not part of the v1 API.
