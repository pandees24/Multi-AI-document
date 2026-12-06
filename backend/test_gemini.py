"""Standalone verification script for Google Gemini LLM API connection.

Validates the configured API key and model name, tests a basic prompt,
and surfaces clear troubleshooting diagnostics for:
  - Target .env absolute path and file existence
  - API key status (missing, placeholder, or configured length - NEVER printing the key)
  - Google Gemini API responses, invalid keys (HTTP 400), rate limits (HTTP 429),
    and network errors.
"""

import os
import sys
import time
from pathlib import Path

# Add project root to sys.path so backend imports work regardless of execution folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_env_file_path, get_settings
from backend.app.exceptions import ConfigurationError


def verify_gemini_connection() -> bool:
    """Tests connection to Gemini API with robust error diagnostics."""
    print("=" * 65)
    print(" Google Gemini API Connection Test ")
    print("=" * 65)

    env_path = get_env_file_path()
    env_exists = env_path.is_file()

    print(f"Target .env Path : {env_path}")
    print(f".env File Exists : {'YES' if env_exists else 'NO (File not found!)'}")

    settings = get_settings()
    api_key = settings.gemini_api_key
    model_name = settings.gemini_model.strip()

    print(f"Target Model     : {model_name}")

    # Determine key status without ever exposing the key characters
    if not api_key:
        key_status = "[MISSING] (Length: 0 chars)"
    elif api_key == "your_gemini_api_key_here":
        key_status = f"[PLACEHOLDER] (Length: {len(api_key)} chars - default template string)"
    else:
        key_status = f"[CONFIGURED] (Length: {len(api_key)} chars - secret masked)"

    print(f"API Key Status   : {key_status}")
    print("-" * 65)

    if not env_exists:
        print("\n[ACTION REQUIRED] The .env file does not exist at the target path.")
        print("Run the following PowerShell command from the project root:")
        print("  Copy-Item .env.example .env")
        print("Then open .env and set your GEMINI_API_KEY.")
        return False

    if not api_key or api_key == "your_gemini_api_key_here":
        print("\n[ACTION REQUIRED] GEMINI_API_KEY is currently a placeholder.")
        print("To enable Gemini:")
        print(f"  1. Open: {env_path}")
        print("  2. Replace 'your_gemini_api_key_here' with your real Gemini API key.")
        print("     (Get a free key from: https://aistudio.google.com/)")
        print("  3. Save the file and re-run this test script.")
        print("-" * 65)
        print("Status: Waiting for real API key to be added.")
        return False

    try:
        from google import genai
        from google.genai.errors import APIError
    except ImportError as e:
        print(f"\n[FAIL] 'google-genai' SDK is not installed in the active environment: {e}")
        print("Run: pip install google-genai")
        return False

    try:
        print(f"Connecting to Gemini API using model '{model_name}'...")
        client = genai.Client(api_key=api_key)

        test_prompt = (
            "You are testing the Multimodal AI Document Assistant connection. "
            "Reply with exactly one sentence confirming your model identity and that you are online."
        )

        start_time = time.perf_counter()
        response = client.models.generate_content(
            model=model_name,
            contents=test_prompt,
        )
        elapsed_sec = time.perf_counter() - start_time

        reply_text = response.text.strip() if response.text else "[Empty response]"

        print("-" * 65)
        print("[SUCCESS] Gemini API responded successfully!")
        print(f"Latency  : {elapsed_sec:.2f}s")
        print(f"Response : {reply_text}")
        print("=" * 65)
        return True

    except APIError as e:
        error_msg = str(e)
        code = getattr(e, "code", None)
        status = getattr(e, "status", "")

        print("\n[FAIL] Gemini API returned an error:")
        print(f"  Status/Code: {status} ({code})")
        print(f"  Details    : {error_msg}")

        if "API_KEY_INVALID" in error_msg or code in (400, 403):
            print("\nDiagnosis: The configured GEMINI_API_KEY is invalid or unauthorized.")
            print("Action: Check your key at https://aistudio.google.com/ and update .env.")
        elif "RESOURCE_EXHAUSTED" in error_msg or code == 429:
            print("\nDiagnosis: Rate limit or free quota reached.")
            print("Action: Wait 60 seconds or verify quota in Google AI Studio.")
        elif "NOT_FOUND" in error_msg or code == 404:
            print(f"\nDiagnosis: Model '{model_name}' was not found or is unavailable for your key.")
            print("Action: Run the following to see models available for your API key:")
            print("  .venv\\Scripts\\python.exe backend\\list_models.py")
            print("Then update GEMINI_MODEL in your .env with a name from that list.")
        return False

    except Exception as e:
        err_str = str(e)
        print(f"\n[FAIL] Connection or runtime exception: {err_str}")
        if "getaddrinfo failed" in err_str or "ConnectError" in err_str:
            print("\nDiagnosis: Network/DNS resolution failure.")
            print("Action: Check internet access or firewall settings.")
        return False


if __name__ == "__main__":
    success = verify_gemini_connection()
    sys.exit(0 if success else 1)
