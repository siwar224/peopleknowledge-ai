# PeopleKnowledge API

Web layer of PeopleKnowledge AI (FastAPI). It only wires HTTP to the RAG phases in `ingestion/`, `retrieval/`, `generation/` and `evaluation/`.

Main endpoints:

- `POST /api/search`: retrieve ranked chunks;
- `POST /api/answer`: retrieve evidence, build the context and prompt, call the configured model, validate citations, and return the answer;
- `POST /api/v1/answer`: private answer endpoint for the HR backend;
- `POST /api/v1/route`: private source selection for the HR assistant;
- `GET /api/gold`: load the evaluation questions;
- `GET /api/profile-options`: load stable profile identifiers for the web interface.

The web interface at `/` displays the generated answer, trusted sources, gold-question comparison, and retrieval diagnostics.

## HR backend integration

Set `RAG_MODE=integration` before starting the RAG service for the HR backend:

```powershell
$env:RAG_MODE = "integration"
python -m uvicorn peopleknowledge.api.main:app --port 8000
```

Integration mode registers only `GET /health`, `POST /api/v1/answer`, and `POST /api/v1/route`. The assistant,
dashboard, history, pipeline, demo search, and interactive API documentation return `404`.
`RAG_MODE=local` is the default and includes the demo and documentation. Restart the
service after switching modes. Keep the integration service on the backend network.

Configure one source for the HR backend's public RSA PEM (at least 2048 bits):
`HR_JWT_PUBLIC_KEY` for the inline PEM or `HR_JWT_PUBLIC_KEY_PATH` for a file path.
The inline setting accepts a double-quoted value with `\n` between PEM lines.
The HR backend holds the matching private signing key. The defaults
for `HR_JWT_ISSUER` and `HR_JWT_AUDIENCE` are `peopleknowledge-hr-backend` and
`peopleknowledge-rag`. Use those values in the issued token or configure both services
with matching values.

Send `Authorization: Bearer <token>` with an `RS256` JWT containing `iss`, `aud`,
`sub` (an opaque employee ID), `iat` and `exp` (integer Unix seconds, at most five
minutes apart), and `document_scopes` (an array of scope names, which may be empty).
For the answer endpoint, the HR backend also signs the linked employee's `contract_type`
label when available. PeopleKnowledge resolves it against the stable IDs and aliases in
`company_profile.yaml`. The signed label sets the employment type used in the prompt and
retrieval. A body-supplied employment type cannot choose the contract.

### Document access

The server-side `datasets/metadata/access_matrix.yaml` assigns one scope to each approved
document version. `ACCESS_MATRIX_PATH` can point to a separate deployment file. The six
fictional demo versions are marked `public` and are available to both API routes and the
local demo. Only assign `public` to documents approved for demo access. To restrict a new
version, add an entry such as:

```yaml
- version_id: HR-900-v1.0
  scope: payroll
```

Only an HR token whose signed `document_scopes` contains `payroll` can retrieve that version.
Every other token gets only the versions allowed by its own scopes, plus `public` versions.
An unlisted version is excluded. A missing, malformed, or duplicate policy returns `503`.
The demo's `/api/search` and `/api/answer` retrieve `public` versions only. Qdrant applies the
allowlist before returning vector hits or loading payloads for keyword ranking. Policy edits
apply to subsequent requests without re-embedding documents because the filter uses the
existing `document.version_id` payload field. Review old demo history separately when
reclassifying a formerly public document, since saved answers predate policy changes.

### Contract applicability

For private HR answers, an access rule can also list `employment_types` for a whole
version or `sections` for individual section numbers. Use the profile IDs and quote
section numbers in YAML. For example:

```yaml
- version_id: HR-005-v1.2
  scope: public
  sections:
    "6.1": [cdi]
    "6.3": [cdd, stagiaire]
```

Permissions, contract applicability and policy effective dates are checked before
both semantic and keyword retrieval. Entries without a contract restriction remain
common. A missing or unmapped contract can use common sources. These applicability
labels do not replace `scope` permissions. Metadata changes do not require reindexing.

### Request and response

Example request body:

```json
{
  "question": "How do I request leave?",
  "user_context": {"employment_type": "cdi"}
}
```

The response contains `request_id`, `status` (`complete`, `partial`, or `not_found`),
`answer`, and `citations`. Each citation contains `document_id`, `section`, `title`,
`version`, and `pages`. `user_context` is optional and affects relevance. Private
requests do not enter the demo history or live pipeline feed.

`401` means the token is missing or invalid. `422` means the request body failed validation.
`503` means verification, the access policy, retrieval, or generation is unavailable.
The schema and bearer scheme are visible at `/docs` in local mode.

### Leave assistant routing (T-43)

`POST /api/v1/route` uses the same HR bearer token and the configured generator.
It takes a `question`, the company's `reference_date` (`YYYY-MM-DD`), and a list of
available policy options (`code`, `name`, `tracks_balance`). It also accepts optional
`conversation_history`: up to 12 earlier messages, ordered oldest first, each with
`role` (`user` or `assistant`) and `content` (text). Omit it or send `[]` on the first
turn. The configured model receives those messages as context for resolving follow-ups.
The route returns a validated plan with `language`, `balance`, `preview`, `policy_question`,
and `clarification`. It does not retrieve documents or persist conversation history.
The HR backend validates the plan and runs personal lookups for the signed-in employee.
The separate `/api/v1/answer` call handles the policy question.

To evaluate the configured model against fixed French and English cases, run
`python scripts/evaluate_hr_routing.py` from the PeopleKnowledge repository. This sends
fictional examples to the configured model and reports exact operation and argument
matches. It does not test database authorization or document citation accuracy.

Run the integration tests from the repository root:

```powershell
python -m pytest tests/api/test_answer_api.py -k "private_answer or document_access or integration_mode"
```

The tests generate a temporary fake HR key pair and exercise the real FastAPI route with
an in-memory index and a fake generator. The payroll test sends the same question with
payroll and employee tokens and checks the prompt, reranker inputs, and returned citations.
