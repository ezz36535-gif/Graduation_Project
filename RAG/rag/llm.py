"""الاتصال بالـ LLM. لو غيّرتوا المزوّد، التعديل هنا بس.

v2: لو الموديل الأساسي فشل بـ 429/500/503 (أو 404) بعد إعادة المحاولة،
بنقع تلقائيًا على LLM_FALLBACK_MODEL بدل ما العملية كلها تقع.
"""
import os
import time

from config import LLM_FALLBACK_MODEL, LLM_MODEL

RETRYABLE = (429, 500, 503)


def _models():
    models = [LLM_MODEL]
    if LLM_FALLBACK_MODEL and LLM_FALLBACK_MODEL != LLM_MODEL:
        models.append(LLM_FALLBACK_MODEL)
    return models


def ask(prompt, schema=None, retries=3, sleep=time.sleep):
    from google import genai
    from google.genai import errors, types

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("مفيش GEMINI_API_KEY في متغيرات البيئة")
    client = genai.Client(api_key=key)

    cfg = {"temperature": 0.3}
    if schema is not None:
        cfg["response_mime_type"] = "application/json"
        cfg["response_json_schema"] = schema.model_json_schema()

    last_error = None
    for model in _models():
        for attempt in range(retries):
            try:
                res = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(**cfg))
                if not res.text:
                    raise RuntimeError("الموديل رجّع رد فاضي")
                return res.text
            except errors.APIError as e:
                last_error = e
                if e.code == 404:
                    break  # موديل مش موجود: جرّب الاحتياطي على طول
                if e.code not in RETRYABLE:
                    raise
                if attempt < retries - 1:
                    sleep(20 * (attempt + 1))
        # خلصت محاولات الموديل ده: كمّل للاحتياطي لو موجود
    raise last_error if last_error else RuntimeError("الموديل رجّع رد فاضي")
