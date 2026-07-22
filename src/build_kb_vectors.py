"""
build_kb_vectors.py — Offline pre-computation for KB vectors.
Saves pre-computed PointStruct objects to data/kb_points.pkl for INSTANT zero-delay loading in Streamlit.
"""
import asyncio
import json
import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIR
from qdrant_store import semantic_chunk, batch_embed_text, text_to_sparse
from qdrant_client.models import PointStruct
import uuid

async def precompute_kb_points():
    kb_path = os.path.join(DATA_DIR, "mini_kb.json")
    if not os.path.exists(kb_path):
        print(f"Error: {kb_path} not found.")
        return

    with open(kb_path, "r", encoding="utf-8") as f:
        kb_items = json.load(f)

    print(f"Pre-computing embeddings for {len(kb_items)} KB items...")
    all_points = []

    for idx, item in enumerate(kb_items):
        full_text = item.get("content", "")
        if not full_text:
            continue
        
        chunks = await semantic_chunk(full_text)
        if not chunks:
            continue

        title = item.get("title", "").strip()
        contextual_chunks = [f"[{title}] {c}" if title else c for c in chunks]
        embeddings = await batch_embed_text(contextual_chunks)

        for i, (chunk_text, ctx_text, dense) in enumerate(zip(chunks, contextual_chunks, embeddings)):
            sparse = text_to_sparse(ctx_text)
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{item['id']}_chunk_{i}"))
            
            all_points.append(PointStruct(
                id=point_id,
                vector={"dense": dense, "sparse": sparse},
                payload={
                    "source_id": item["id"],
                    "title": title,
                    "content": ctx_text,
                    "parent_content": full_text,
                    "category": item.get("category", ""),
                    "chunk_index": i,
                    "tags": item.get("tags", []),
                },
            ))
        print(f"  [{idx+1}/{len(kb_items)}] '{title[:40]}...' -> {len(chunks)} chunks")

    pkl_path = os.path.join(DATA_DIR, "kb_points.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(all_points, f)

    print(f"\nSUCCESS: Pre-computed {len(all_points)} vectors saved to {pkl_path}")

if __name__ == "__main__":
    asyncio.run(precompute_kb_points())
