#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mac側で実行。構造化JSONL(解答/問題) -> チャンク化 -> GPU機で埋め込み -> ローカル保存。
8GB Mac でも動くよう、ベクトルは numpy の .npz に素朴に持つ（数千件なら十分高速）。

使い方:
  python build_index.py \
      --answers ../data/combined_answers.jsonl \
      --questions ../data/combined_questions.jsonl \
      --gpu http://192.168.0.20:8900 \
      --out ../data/index

出力: index.npz (vectors), chunks.jsonl (本文とメタ)
"""
import argparse, json, requests, numpy as np
from pathlib import Path

def load_jsonl(p):
    if not p or not Path(p).exists(): return []
    out=[]
    for l in open(p, encoding="utf-8"):
        l=l.strip()
        if l: out.append(json.loads(l))
    return out

def chunk_answers(rows):
    """解答は (section,big,sub) 単位で answer+explanation を1チャンクに束ねる。"""
    chunks=[]
    for r in rows:
        body = (r.get("answer_text","") or "").strip()
        exp  = (r.get("explanation","") or "").strip()
        if r.get("is_dummy_text"):   # ダミーは検索ノイズなので除外
            continue
        text_parts=[]
        pos = " ".join(filter(None,[r.get("section"), 
              ("大"+r["big_question"]) if r.get("big_question") else None,
              r.get("sub_question"), r.get("detail_question")]))
        if body: text_parts.append(f"問{pos}の答え: {body}")
        if exp:  text_parts.append(f"解説: {exp}")
        if not text_parts: continue
        chunks.append({
            "chunk_id": r["file_id"],
            "kind": "answer",
            "unit": r.get("unit_title",""),
            "section": r.get("section",""),
            "path": pos,
            "text": " ".join(text_parts),
            "needs_review": r.get("needs_review",False),
        })
    return chunks

def chunk_questions(rows):
    """問題は question_text を1チャンクに。図依存フラグを保持（後で回答制御に使う）。"""
    chunks=[]
    for r in rows:
        q=(r.get("question_text","") or "").strip()
        if not q: continue
        pos = " ".join(filter(None,[r.get("section"),
              ("大"+r["big_question"]) if r.get("big_question") else None,
              r.get("sub_question"), r.get("detail_question")]))
        chunks.append({
            "chunk_id": r["file_id"],
            "kind": "question",
            "unit": r.get("unit_title",""),
            "section": r.get("section",""),
            "path": pos,
            "text": q,
            "requires_figure": r.get("requires_figure",False),
            "figure_refs": r.get("figure_refs",[]),
        })
    return chunks

def embed_via_gpu(texts, gpu_url, batch=64):
    vecs=[]
    for i in range(0,len(texts),batch):
        part=texts[i:i+batch]
        r=requests.post(f"{gpu_url}/embed", json={"texts":part}, timeout=120)
        r.raise_for_status()
        vecs.extend(r.json()["vectors"])
        print(f"  embedded {min(i+batch,len(texts))}/{len(texts)}")
    return np.array(vecs, dtype=np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--answers"); ap.add_argument("--questions")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", default="../data/index")
    a=ap.parse_args()

    outdir=Path(a.out); outdir.mkdir(parents=True, exist_ok=True)

    chunks = chunk_answers(load_jsonl(a.answers)) + chunk_questions(load_jsonl(a.questions))
    print(f"total chunks: {len(chunks)}")
    if not chunks:
        print("チャンクが空です。入力パスを確認してください。"); return

    print("GPU機で埋め込み中…")
    vecs = embed_via_gpu([c["text"] for c in chunks], a.gpu)

    np.savez_compressed(outdir/"index.npz", vectors=vecs)
    with open(outdir/"chunks.jsonl","w",encoding="utf-8") as f:
        for c in chunks: f.write(json.dumps(c,ensure_ascii=False)+"\n")
    print(f"保存: {outdir}/index.npz ({vecs.shape}), {outdir}/chunks.jsonl")

if __name__=="__main__":
    main()
