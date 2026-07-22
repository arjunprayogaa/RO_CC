"""
qdrant_store.py — Qdrant in-memory store dengan semantic chunking + parent-child + hybrid search.

Diadaptasi dari Croffle CS:
- embeddings.py → semantic_chunk(), embed_text(), batch_embed_text()
- ingest.py → parent-child payload structure
- search.py → hybrid dense+sparse + RRF fusion + BM25 sparse

Arsitektur:
- Semantic Chunking: potong berdasarkan makna (cosine similarity antar kalimat)
- Parent-Child: cari via child chunk, generate dari parent document (konteks utuh)
- Hybrid Search: Dense (cosine) + Sparse (BM25-style) → RRF fusion
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import uuid
import time
from collections import defaultdict
from typing import Optional

import numpy as np
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, SparseIndexParams,
    Distance, PointStruct, SparseVector,
    Prefetch, FusionQuery, Fusion,
)

try:
    from config import (
        GEMINI_API_KEY, EMBED_MODEL, DENSE_DIM,
        COLLECTION_NAME, INDONESIAN_STOPWORDS, DATA_DIR
    )
except ImportError:
    from src.config import (
        GEMINI_API_KEY, EMBED_MODEL, DENSE_DIM,
        COLLECTION_NAME, INDONESIAN_STOPWORDS, DATA_DIR
    )
try:
    from metrics import tracker
except ImportError:
    from src.metrics import tracker

logger = logging.getLogger("qdrant_store")
logging.basicConfig(level=logging.INFO)

# ── Gemini Client ──
_client: Optional[genai.Client] = None

def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# ── Qdrant Client (in-memory) ──
_qdrant: Optional[QdrantClient] = None

def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(":memory:")
        _qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            },
        )
        logger.info(f"Created in-memory Qdrant collection '{COLLECTION_NAME}'")
    return _qdrant


# ══════════════════════════════════════════════════════════════════════════════
# Embedding Functions (dari Croffle CS embeddings.py)
# ══════════════════════════════════════════════════════════════════════════════

async def embed_text(text: str) -> list[float]:
    """Generate single dense embedding via Gemini."""
    client = _get_client()
    try:
        result = await asyncio.to_thread(
            client.models.embed_content,
            model=EMBED_MODEL,
            contents=text,
        )
        return result.embeddings[0].values
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        return [0.0] * DENSE_DIM


async def batch_embed_text(texts: list[str]) -> list[list[float]]:
    """Batch embed multiple strings in one API call."""
    client = _get_client()
    if not texts:
        return []
    try:
        result = await asyncio.to_thread(
            client.models.embed_content,
            model=EMBED_MODEL,
            contents=texts,
        )
        return [e.values for e in result.embeddings]
    except Exception as e:
        logger.error(f"Batch embedding error: {e}")
        return [[0.0] * DENSE_DIM] * len(texts)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Semantic Chunking (dari Croffle CS embeddings.py)
# ══════════════════════════════════════════════════════════════════════════════

async def semantic_chunk(text: str, threshold: float = 0.75) -> list[str]:
    """
    Split text into semantic chunks:
    1. Split into sentences using regex
    2. Embed each sentence (batch call)
    3. Merge adjacent sentences with cosine similarity > threshold
    4. Enforce minimum chunk length 200 chars
    """
    text = re.sub(r"\s+", " ", text).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?\n]) +", text) if s.strip()]
    
    if not sentences:
        return [text] if text else []
    if len(sentences) == 1:
        return [text]
    
    embeddings = await batch_embed_text(sentences)
    
    chunks: list[str] = []
    current: list[str] = [sentences[0]]
    current_len = len(sentences[0])
    
    for i in range(1, len(sentences)):
        sim = _cosine_sim(embeddings[i - 1], embeddings[i])
        if sim > threshold or current_len < 200:
            current.append(sentences[i])
            current_len += len(sentences[i]) + 2
        else:
            chunks.append(" ".join(current))
            current = [sentences[i]]
            current_len = len(sentences[i])
    
    if current:
        chunks.append(" ".join(current))
    
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# Sparse Vector / BM25 (dari Croffle CS search.py)
# ══════════════════════════════════════════════════════════════════════════════

def text_to_sparse(text: str) -> SparseVector:
    """
    BM25-style sparse vector dari term frequencies.
    Filter Indonesian stopwords.
    """
    clean_text = "".join(c if c.isalnum() or c.isspace() else " " for c in text.lower())
    tokens = [t for t in clean_text.split() if t not in INDONESIAN_STOPWORDS]
    if not tokens:
        return SparseVector(indices=[], values=[])
    tf: dict[int, float] = defaultdict(float)
    for token in tokens:
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 100_000
        tf[idx] += 1.0
    indices = list(tf.keys())
    values = [v / len(tokens) for v in tf.values()]
    return SparseVector(indices=indices, values=values)


# ══════════════════════════════════════════════════════════════════════════════
# Ingestion (dari Croffle CS ingest.py)
# ══════════════════════════════════════════════════════════════════════════════

async def ingest_kb_items(kb_items: list[dict]) -> int:
    """
    Ingest KB items ke Qdrant. Utamakan memuat pre-computed vectors dari data/kb_points.pkl.
    """
    qdrant = get_qdrant()
    
    # Check if pre-computed pickle cache exists
    pkl_path = os.path.join(DATA_DIR, "kb_points.pkl")
    if os.path.exists(pkl_path):
        import pickle
        try:
            with open(pkl_path, "rb") as f:
                points = pickle.load(f)
            if points:
                qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
                logger.info(f"INSTANT LOAD: Loaded {len(points)} pre-computed vectors from {pkl_path}")
                return len(points)
        except Exception as e:
            logger.error(f"Failed to load pickle cache: {e}. Falling back to live embedding.")

    total_points = 0
    
    for item in kb_items:
        full_text = item.get("content", "")
        if not full_text:
            continue
        
        # Semantic chunk
        chunks = await semantic_chunk(full_text)
        if not chunks:
            continue
        
        title = item.get("title", "").strip()
        
        # Contextual prefix
        contextual_chunks = []
        for chunk_text in chunks:
            if title:
                contextual_chunks.append(f"[{title}] {chunk_text}")
            else:
                contextual_chunks.append(chunk_text)
        
        # Batch embed
        embeddings = await batch_embed_text(contextual_chunks)
        
        # Build points
        points: list[PointStruct] = []
        for i, (chunk_text, ctx_text, dense) in enumerate(zip(chunks, contextual_chunks, embeddings)):
            sparse = text_to_sparse(ctx_text)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{item['id']}_chunk_{i}"))
            
            points.append(PointStruct(
                id=point_id,
                vector={"dense": dense, "sparse": sparse},
                payload={
                    "source_id": item["id"],
                    "title": title,
                    "content": ctx_text,           # child chunk (dengan title prefix)
                    "parent_content": full_text,    # parent document (utuh)
                    "category": item.get("category", ""),
                    "chunk_index": i,
                    "tags": item.get("tags", []),
                },
            ))
        
        if points:
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            total_points += len(points)
            logger.info(f"  Ingested '{title}': {len(points)} chunks")
    
    logger.info(f"Total ingested: {total_points} points from {len(kb_items)} KB items")
    return total_points


# ══════════════════════════════════════════════════════════════════════════════
# Hybrid Search (dari Croffle CS search.py)
# ══════════════════════════════════════════════════════════════════════════════

async def hybrid_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Hybrid dense + sparse search dengan RRF fusion.
    
    1. Embed query → dense vector
    2. Query → sparse vector (BM25)
    3. Qdrant query_points: Prefetch dense + sparse → RRF fusion
    4. Return top_k results dengan parent_content
    """
    qdrant = get_qdrant()
    
    start_ms = time.perf_counter()
    dense_vec = await embed_text(query)
    sparse_vec = text_to_sparse(query)
    
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vec, limit=top_k * 3, using="dense"),
            Prefetch(query=sparse_vec, limit=top_k * 3, using="sparse"),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    
    latency_ms = int((time.perf_counter() - start_ms) * 1000)
    
    res_list = [
        {"id": str(r.id), "score": r.score, "payload": r.payload or {}}
        for r in results.points
    ]
    
    logger.info(f"Hybrid search: '{query[:50]}...' → {len(res_list)} hits in {latency_ms}ms")
    return res_list


# ── CLI Entry Point ──
if __name__ == "__main__":
    import os
    
    kb_path = os.path.join(DATA_DIR, "mini_kb.json")
    if not os.path.exists(kb_path):
        print(f"ERROR: {kb_path} not found. Run knowledge_extractor.py first.")
        exit(1)
    
    with open(kb_path, 'r') as f:
        kb_items = json.load(f)
    
    print(f"Loaded {len(kb_items)} KB items")
    
    # Ingest
    total = asyncio.run(ingest_kb_items(kb_items))
    print(f"Ingested {total} points")
    
    # Test search
    test_queries = [
        "top up tidak masuk",
        "cashout tertunda berapa lama",
        "cara ganti password",
        "crypto saya hilang",
        "bagaimana cara registrasi",
    ]
    
    print("\n=== TEST SEARCH ===")
    for q in test_queries:
        results = asyncio.run(hybrid_search(q, top_k=3))
        print(f"\nQuery: '{q}'")
        for r in results:
            print(f"  [{r['score']:.3f}] {r['payload'].get('title', 'No title')}")
            print(f"         {r['payload'].get('content', '')[:100]}...")
