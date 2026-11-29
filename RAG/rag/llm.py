"""الاتصال بالـ LLM. لو غيّرتوا المزوّد، التعديل هنا بس."""
import os
import time

from config import LLM_MODEL


def ask(prompt, schema=None, retries=3):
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

    for attempt in range(retries):
        try:
            res = client.models.generate_content(
                model=LLM_MODEL, contents=prompt,
                config=types.GenerateContentConfig(**cfg))
            if not res.text:
                raise RuntimeError("الموديل رجّع رد فاضي")
            return res.text
        except errors.APIError as e:
            # 429 = الحد المجاني، 500/503 = ضغط على السيرفر
            if e.code not in (429, 500, 503) or attempt == retries - 1:
                raise
            time.sleep(20 * (attempt + 1))
