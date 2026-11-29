"""الإعدادات. ممكن تغيّرها بمتغيرات البيئة من غير ما تعدّل الكود."""
import os

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
DB_DIR = os.getenv("DB_DIR", "chroma_db")

# موديل e5 بيقطع أي نص أطول من 512 token، علشان كده الأجزاء صغيرة
CHUNK_WORDS = 180
OVERLAP_WORDS = 30
