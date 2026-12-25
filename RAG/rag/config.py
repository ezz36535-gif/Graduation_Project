"""الإعدادات. ممكن تغيّرها بمتغيرات البيئة من غير ما تعدّل الكود."""
import os

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
# موديل احتياطي لو الأساسي رجع 429/500/503 بعد إعادة المحاولة (اتجرب واشتغل فورًا)
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")
DB_DIR = os.getenv("DB_DIR", "chroma_db")

# موديل e5 بيقطع أي نص أطول من 512 token، علشان كده الأجزاء صغيرة
CHUNK_WORDS = 180
OVERLAP_WORDS = 30
