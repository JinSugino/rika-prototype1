#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU機（GTX 1060 6GB）で動かす埋め込み専用サーバ。
  /embed : テキスト配列 -> 埋め込みベクトル配列 (bge-m3)

このサーバはLLMを一切ロードしない。埋め込みモデルだけなら6GBで余裕。
Pascal世代(GTX 1060, Compute 6.1, bf16非対応)でも problem なく動く。

解説LLMは別サーバ chat_server_llamacpp.py（後日）で追加する構成。
まずは「LLMなしの骨格」を確実に立ち上げるためのサーバ。

起動:
  pip install fastapi uvicorn "sentence-transformers>=3" torch
  python embed_server.py       # 0.0.0.0:8900 で待受
  # 初回は bge-m3 のダウンロードが走る（約2GB）
"""
import os
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    HAS_CUDA = False

from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
PORT        = int(os.environ.get("PORT", "8900"))

app = FastAPI(title="Rika Tutor Embed Backend (GTX1060)")

print(f"[load] embed = {EMBED_MODEL}  device = {'cuda' if HAS_CUDA else 'cpu'}")
# bge-m3 は fp32/fp16 どちらでも動く。1060はfp16でVRAMを節約できる。
embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if HAS_CUDA else "cpu")
if HAS_CUDA:
    try:
        embedder.half()   # fp16でVRAM節約（bge-m3は6GBに十分収まる）
    except Exception as e:
        print("[warn] half()失敗、fp32で継続:", e)

class EmbedReq(BaseModel):
    texts: List[str]
    is_query: bool = False

@app.post("/embed")
def embed(req: EmbedReq):
    if not req.texts:
        return {"vectors": [], "dim": 0}
    vecs = embedder.encode(req.texts, normalize_embeddings=True, batch_size=16)
    return {"vectors": [v.tolist() for v in vecs], "dim": len(vecs[0])}

@app.get("/health")
def health():
    info = {"ok": True, "embed_model": EMBED_MODEL, "cuda": HAS_CUDA, "llm": False}
    if HAS_CUDA:
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            info["vram_free_gb"] = round(free/1e9, 2)
            info["vram_total_gb"] = round(total/1e9, 2)
        except Exception:
            pass
    return info

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
