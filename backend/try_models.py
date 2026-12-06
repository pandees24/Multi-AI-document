"""Utility script to discover and test Gemini candidate models against the configured API key.

Tests candidate models with a minimal prompt ("Reply with the single word: ok"),
single attempt, 15 second timeout, and a 2 second pause between calls.
Performs a second pass on 503 (high demand) models after a 20 second wait.
NEVER prints, logs, or stores the API key anywhere.
"""

import concurrent.futures
import sys
import time
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings


def get_candidate_models(client) -> List[str]:
    """Retrieves and filters candidate models available for the key.

    Filter rules:
    - Supports generateContent.
    - Has 'flash' or 'lite' in name, or ends with '-latest'.
    - Skips image, audio, embedding, tts, and preview/experimental models.
    """
    models = client.models.list()
    candidates = []

    skip_keywords = [
        "image", "audio", "embedding", "embed", "tts", "preview",
        "exp", "experimental", "transcribe", "translate", "live",
        "computer-use", "robotics",
    ]

    for m in models:
        name = getattr(m, "name", "")
        short_name = name.replace("models/", "")
        lower_name = short_name.lower()

        # Check generation support
        supported = getattr(m, "supported_actions", None) or []
        if supported and not any("generateContent" in str(act) for act in supported):
            continue

        # Must have flash, lite, or be a -latest alias
        has_flash_or_lite = (
            "flash" in lower_name
            or "lite" in lower_name
            or lower_name.endswith("-latest")
        )
        if not has_flash_or_lite:
            continue

        # Skip unwanted categories
        if any(kw in lower_name for kw in skip_keywords):
            continue

        candidates.append(short_name)

    # Sort uniquely while preserving order
    unique_candidates = []
    for c in candidates:
        if c not in unique_candidates:
            unique_candidates.append(c)

    return sorted(unique_candidates)


def extract_status_reason(e: Exception) -> Tuple[str, int | None]:
    """Extracts a short, concise status code reason without dumping stack or details."""
    code = getattr(e, "code", None)
    status = getattr(e, "status", None)

    if code:
        return f"HTTP {code} ({status or 'Error'})", code

    err_str = str(e).lower()
    if "503" in err_str or "unavailable" in err_str or "high demand" in err_str:
        return "HTTP 503 (High Demand)", 503
    if "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str:
        return "HTTP 429 (Rate Limit)", 429
    if "404" in err_str or "not found" in err_str:
        return "HTTP 404 (Not Found)", 404
    if "400" in err_str or "invalid" in err_str:
        return "HTTP 400 (Bad Request)", 400
    if "403" in err_str or "permission" in err_str:
        return "HTTP 403 (Forbidden)", 403
    if "timed out" in err_str or "timeout" in err_str:
        return "Timeout (15s)", None
    return "Error", code


def test_single_model(client, model_name: str, timeout_sec: float = 15.0) -> Tuple[bool, str, int | None]:
    """Attempts a single prompt generation with 15s timeout."""
    test_prompt = "Reply with the single word: ok"

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            client.models.generate_content,
            model=model_name,
            contents=test_prompt,
        )
        try:
            resp = future.result(timeout=timeout_sec)
            txt = resp.text.strip() if resp and resp.text else ""
            return True, f"Response: '{txt[:15]}'", None
        except concurrent.futures.TimeoutError:
            return False, "Timeout (>15s)", None
        except Exception as e:
            reason, code = extract_status_reason(e)
            return False, reason, code


def main():
    settings = get_settings()
    api_key = settings.gemini_api_key

    if not api_key or api_key == "your_gemini_api_key_here":
        print("[FAIL] GEMINI_API_KEY is not configured in .env.")
        sys.exit(1)

    try:
        from google import genai
    except ImportError:
        print("[FAIL] google-genai package is not installed.")
        sys.exit(1)

    print("=" * 65)
    print(" Gemini Model Availability Probe ")
    print("=" * 65)
    print(f"API Key Length   : {len(api_key)} chars (secret masked)")
    print("Timeout per call : 15s")
    print("Pause between    : 2s")
    print("-" * 65)

    client = genai.Client(api_key=api_key)

    try:
        candidates = get_candidate_models(client)
    except Exception as e:
        reason, _ = extract_status_reason(e)
        print(f"[FAIL] Failed to list models from Gemini API: {reason}")
        sys.exit(1)

    print(f"Discovered {len(candidates)} candidate model(s):")
    for c in candidates:
        print(f"  - {c}")
    print("-" * 65)

    working_models: List[str] = []
    models_503: List[str] = []
    model_status: dict[str, str] = {}

    print("\n--- PASS 1: TESTING CANDIDATE MODELS ---")
    for idx, model in enumerate(candidates, start=1):
        print(f"[{idx}/{len(candidates)}] Testing: {model:<30} ... ", end="", flush=True)
        start_t = time.perf_counter()
        success, reason, code = test_single_model(client, model, timeout_sec=15.0)
        elapsed = time.perf_counter() - start_t

        if success:
            print(f"[OK] ({elapsed:.2f}s) - {reason}")
            working_models.append(model)
            model_status[model] = "OK"
        else:
            print(f"[FAIL] ({elapsed:.2f}s) - {reason}")
            model_status[model] = reason
            if code == 503 or "503" in reason:
                models_503.append(model)

        time.sleep(2)

    # Pass 2: Retry models that hit 503
    if models_503 and not working_models:
        print(f"\nNo models succeeded in Pass 1. Found {len(models_503)} model(s) that failed with 503.")
        print("Waiting 20 seconds before Pass 2 retry as requested...")
        time.sleep(20)

        print("\n--- PASS 2: RETRYING 503 MODELS ---")
        for idx, model in enumerate(models_503, start=1):
            print(f"[{idx}/{len(models_503)}] Re-testing: {model:<28} ... ", end="", flush=True)
            start_t = time.perf_counter()
            success, reason, code = test_single_model(client, model, timeout_sec=15.0)
            elapsed = time.perf_counter() - start_t

            if success:
                print(f"[OK] ({elapsed:.2f}s) - {reason}")
                if model not in working_models:
                    working_models.append(model)
                model_status[model] = "OK"
            else:
                print(f"[FAIL] ({elapsed:.2f}s) - {reason}")
                model_status[model] = reason

            time.sleep(2)
    elif models_503 and working_models:
        print(f"\n{len(working_models)} model(s) already working. Will still test 503 candidates in Pass 2.")
        print("Waiting 20 seconds before Pass 2 retry...")
        time.sleep(20)
        print("\n--- PASS 2: RETRYING 503 MODELS ---")
        for idx, model in enumerate(models_503, start=1):
            print(f"[{idx}/{len(models_503)}] Re-testing: {model:<28} ... ", end="", flush=True)
            start_t = time.perf_counter()
            success, reason, code = test_single_model(client, model, timeout_sec=15.0)
            elapsed = time.perf_counter() - start_t

            if success:
                print(f"[OK] ({elapsed:.2f}s) - {reason}")
                if model not in working_models:
                    working_models.append(model)
                model_status[model] = "OK"
            else:
                print(f"[FAIL] ({elapsed:.2f}s) - {reason}")
                model_status[model] = reason

            time.sleep(2)

    print("\n" + "=" * 65)
    print(" SUMMARY OF PROBE RESULTS ")
    print("=" * 65)
    for m, st in model_status.items():
        print(f"  {m:<32} : {st}")
    print("-" * 65)

    if working_models:
        print(f"SUCCESS: {len(working_models)} working model(s) found:")
        print(f"Primary Recommendation : {working_models[0]}")
        fallbacks = working_models[1:]
        if fallbacks:
            print(f"Fallback Models        : {', '.join(fallbacks)}")
        sys.exit(0)
    else:
        print("ALL MODELS FAILED.")
        print("Availability notice: Google Gemini API is currently unavailable / high demand (503).")
        sys.exit(2)


if __name__ == "__main__":
    main()

