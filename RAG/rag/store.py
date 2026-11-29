"""الـ Embeddings والتخزين والبحث (ChromaDB)."""
from functools import lru_cache

from config import DB_DIR, EMBED_MODEL


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(
        "lectures", metadata={"hnsw:space": "cosine"}, embedding_function=None)


def _embed(texts, kind):
    # موديلات e5 محتاجة "query: " أو "passage: " قبل النص
    if "e5" in EMBED_MODEL.lower():
        texts = [f"{kind}: {t}" for t in texts]
    return _model().encode(texts, normalize_embeddings=True).tolist()


def save_chunks(lecture_id, chunks):
    col = _collection()
    vectors = _embed([c["text"] for c in chunks], "passage")
    col.delete(where={"lecture_id": lecture_id})  # لو المحاضرة اتفهرست قبل كده
    col.add(
        ids=[f"{lecture_id}:{c['index']}" for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"lecture_id": lecture_id, "index": c["index"],
                    "start": c["start"], "end": c["end"]} for c in chunks],
    )


def _to_chunks(documents, metadatas):
    return [{"index": m["index"], "start": m["start"], "end": m["end"], "text": d}
            for d, m in zip(documents, metadatas)]


def all_chunks(lecture_id):
    res = _collection().get(where={"lecture_id": lecture_id},
                            include=["documents", "metadatas"])
    if not res["documents"]:
        raise LookupError(f"المحاضرة {lecture_id} مش متفهرسة. شغّل index الأول.")
    return sorted(_to_chunks(res["documents"], res["metadatas"]), key=lambda c: c["index"])


def search(lecture_id, query, k=4):
    res = _collection().query(
        query_embeddings=_embed([query], "query"), n_results=k,
        where={"lecture_id": lecture_id}, include=["documents", "metadatas"])
    if not res["documents"][0]:
        raise LookupError(f"المحاضرة {lecture_id} مش متفهرسة. شغّل index الأول.")
    return _to_chunks(res["documents"][0], res["metadatas"][0])
