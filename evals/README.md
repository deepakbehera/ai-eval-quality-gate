# RAG evaluation quality gate

In PowerShell, change to the repository root, install the evaluation dependencies,
copy the environment template, and run the credential-free dry-run:

```powershell
Set-Location "C:\path\to\ai-eval-quality-gate"
py -3.13 -m venv C:\ai-eval-quality-gate-venv
. C:\ai-eval-quality-gate-venv\Scripts\Activate.ps1
python -m pip install --upgrade --force-reinstall -r requirements-eval.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$env:DRY_RUN = "true"
python -m pytest evals/test_rag_quality_gate.py -v
```

If dependencies were already installed in an environment, activate that
environment and rerun the install command above so Sentry matches the
DeepEval-compatible pin.

The dry-run uses each record's expected answer and labeled mock scores; it does
not call a model API. In Bash, the equivalent test command is:

```bash
DRY_RUN=true pytest evals/test_rag_quality_gate.py -v
```

For live evaluation, set `DRY_RUN=false`, choose `LLM_PROVIDER=groq` or
`LLM_PROVIDER=nvidia_nim`, set `EVAL_MODEL` to a model available to that
provider, and provide the matching `GROQ_API_KEY` or `NVIDIA_API_KEY`. Then run:

```powershell
$env:DRY_RUN = "false"
python -m pytest evals/test_rag_quality_gate.py -v
```

The live path generates context-grounded answers and scores them with DeepEval
and RAGAS. Faithfulness and answer-relevancy thresholds default to `0.85` and
`0.80`; override them with `FAITHFULNESS_THRESHOLD` and
`ANSWER_RELEVANCY_THRESHOLD` respectively. RAGAS answer relevancy uses
deterministic local token embeddings so Groq evaluation does not depend on an
embedding API.
