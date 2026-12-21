import json
import os
import sys

import httpx


def main():
    base_url = os.environ.get("LLM_ALPHA_URL", "http://127.0.0.1:8080")
    try:
        response = httpx.get(f"{base_url}/health", timeout=5)
    except httpx.HTTPError as exc:
        print(
            f"llm-alpha: cannot reach {base_url} ({type(exc).__name__}). "
            "Is the server running? Set LLM_ALPHA_URL if it uses another address.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(json.dumps(response.json(), indent=2))
    # 503 means the platform answered but is unhealthy; surface it in the exit code.
    sys.exit(0 if response.status_code == 200 else 1)
