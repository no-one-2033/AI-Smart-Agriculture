# CI and research application delivery

The GitHub workflow runs CPU unit tests, the Streamlit startup test, dependency checks and synthetic inference on main pushes and pull requests. Main pushes then build the application container and test its health and dashboard inside the container. These checks do not download datasets, train models, or certify model accuracy.

For continuous delivery, run **Verify and deliver research app** manually on main with **publish** selected. It repeats verification and publishes an immutable commit-tagged application image to `ghcr.io/no-one-2033/ai-smart-agriculture`. New GHCR packages default to private; verify visibility before granting package access. Repository GITHUB_TOKEN supplies registry authentication; no personal token is stored in the workflow. Actions are pinned to verified commit hashes and write permission is limited to the container job.

The image contains application code only. Data, checkpoints, DVC caches and credentials are excluded by an allowlist. There is no production hosting destination configured. No experimental model is automatically promoted or deployed. This is tested container delivery, not a hosted production release.

To run a verified image, restore the intended registry and checkpoint directory from your private DVC backup and mount it read-only. Example from a machine with Docker:

```powershell
docker run --rm -p 127.0.0.1:8501:8501 --mount "type=bind,source=C:\path\to\models,target=/app/models,readonly" ghcr.io/no-one-2033/ai-smart-agriculture:COMMIT_SHA
```

Without weights the dashboard starts and explains that models are absent. Container inference uses CPU; laptop CUDA training remains a separate local workflow. Keep the model directory trusted: checkpoints are executable PyTorch artifacts. Results are temporary unless a writable results volume is mounted with UID 10001 permissions.

Model acceptance is separate from code delivery. `python evaluate.py freeze` verifies or creates the frozen diagnostic set; `python evaluate.py run` verifies its image/mask hashes, runs inference and records a fail-closed research acceptance decision. Current diagnostics cannot authorize production: references are pending review, cases already influenced development, and roads miss the draft target. LABEL_POLICY.md and EVALUATION.md describe the fresh reference work needed. The existing local promote/rollback command selects research checkpoints; it is not a production acceptance approval mechanism.

Rollback code by running the previous commit-tagged image; retain the previous mounted model registry/checkpoints separately. DVC local C: backup is inaccessible to GitHub-hosted runners, intentionally. Hosted deployment and remote model delivery require a chosen hosting destination and private artifact storage before adding production CD.

References: [GitHub image publishing](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images), [workflow security](https://docs.github.com/en/actions/reference/security/secure-use).

Use `python evaluate.py run --checkpoint CHECKPOINT_FILENAME` to evaluate a registered experimental candidate without changing the active dashboard model. Each diagnostic report records the checkpoint and its SHA-256; keep earlier reports when comparing candidates. The fixed diagnostic set still cannot authorize production release.
