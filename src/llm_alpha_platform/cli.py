import json
import os

import httpx


def main():
    base_url = os.environ.get("LLM_ALPHA_URL", "http://127.0.0.1:8080")
    response = httpx.get(f"{base_url}/health", timeout=5)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))
