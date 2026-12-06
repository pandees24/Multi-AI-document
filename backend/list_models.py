"""List available Gemini models for the configured API key.

Prints each model's name, display name, and supported generation methods
so you can pick the right value for GEMINI_MODEL in your .env file.

Usage:
    .\.venv\Scripts\python.exe backend\list_models.py

No live API call is required to view this script.
A real call IS made when you run it — it only reads metadata, never your documents.
The API key is never printed.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_env_file_path, get_settings
from backend.app.exceptions import ConfigurationError


def list_available_models() -> None:
    env_path = get_env_file_path()
    settings = get_settings()

    api_key = settings.gemini_api_key

    print("=" * 65)
    print(" Gemini Available Models for Your API Key ")
    print("=" * 65)
    print(f"Target .env Path : {env_path}")
    print(f".env File Exists : {'YES' if env_path.is_file() else 'NO'}")

    if not api_key or api_key == "your_gemini_api_key_here":
        print("\n[ACTION REQUIRED] GEMINI_API_KEY is not set.")
        print(f"Open {env_path} and paste your real key, then re-run this script.")
        sys.exit(1)

    print(f"API Key Status   : [CONFIGURED] (Length: {len(api_key)} chars - secret masked)")
    print("-" * 65)

    try:
        from google import genai
        from google.genai.errors import APIError
    except ImportError as e:
        print(f"\n[FAIL] 'google-genai' SDK not installed: {e}")
        print("Run: pip install google-genai")
        sys.exit(1)

    try:
        client = genai.Client(api_key=api_key)
        models = client.models.list()

        # Filter to models that support text generation (i.e. useful for our app)
        generative = []
        embedding = []

        for m in models:
            supported = getattr(m, "supported_actions", None) or []
            name = getattr(m, "name", "")
            display = getattr(m, "display_name", name)

            # Newer SDK uses supported_generation_methods or similar
            if not supported:
                # Fall back to checking name heuristics
                if "embedding" in name.lower():
                    embedding.append((name, display))
                else:
                    generative.append((name, display))
            else:
                if "generateContent" in supported or "GENERATE_CONTENT" in str(supported):
                    generative.append((name, display))
                elif "embedContent" in supported or "EMBED_CONTENT" in str(supported):
                    embedding.append((name, display))
                else:
                    generative.append((name, display))

        print("\n GENERATIVE MODELS (use these for GEMINI_MODEL in .env)")
        print("-" * 65)
        if generative:
            for name, display in sorted(generative):
                # Strip the "models/" prefix for cleaner display
                short = name.replace("models/", "")
                print(f"  {short:<40}  {display}")
        else:
            print("  (none found — check your API key permissions)")

        print("\n EMBEDDING MODELS (use these for EMBEDDING_MODEL in .env)")
        print("-" * 65)
        if embedding:
            for name, display in sorted(embedding):
                short = name.replace("models/", "")
                print(f"  {short:<40}  {display}")
        else:
            print("  (none found)")

        print("=" * 65)
        print("\nTo use a model, set in your .env:")
        print("  GEMINI_MODEL=<model-name-from-GENERATIVE-list-above>")
        print("Then re-run: .venv\\Scripts\\python.exe backend\\test_gemini.py")

    except APIError as e:
        code = getattr(e, "code", None)
        print(f"\n[FAIL] API Error ({code}): {e}")
        if code in (400, 403):
            print("Diagnosis: API key is invalid or unauthorized.")
        elif code == 429:
            print("Diagnosis: Rate limit reached. Wait 60 seconds and retry.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[FAIL] Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    list_available_models()
