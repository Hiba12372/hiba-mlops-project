from prefect.deployments import run_deployment
from fastapi import FastAPI, Request, HTTPException
import hmac
import hashlib
import os

app = FastAPI()

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
GITHUB_BRANCH = "refs/heads/main"


@app.post("/webhook")
async def github_webhook(request: Request):

    # Recevoir les données envoyées par GitHub
    body = await request.body()

    # Vérifier la signature GitHub
    signature = request.headers.get("X-Hub-Signature-256")

    if not WEBHOOK_SECRET or not signature:
        raise HTTPException(
            status_code=401,
            detail="Missing secret or signature"
        )

    expected_signature = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(
            status_code=401,
            detail="Invalid signature"
        )

    # Lire les informations du push
    data = await request.json()

    if data.get("ref") != GITHUB_BRANCH:
        return {"message": "Ignored: not main branch"}

    print("GitHub push received!")

    # Déclencher le pipeline Prefect
    try:
        flow_run = await run_deployment(
            name="Complete ML Pipeline/all-pipeline",
            timeout=0,
            as_subflow=False
        )

        print("Prefect pipeline triggered!")

        return {
            "message": "Webhook received successfully",
            "flow_run_id": str(flow_run.id)
        }

    except Exception:
        print("Error while triggering Prefect pipeline")
        raise HTTPException(
            status_code=500,
            detail="Could not trigger Prefect pipeline"
        )
