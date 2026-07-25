#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mac側オーケストレーション。8GBでも軽い。
  - ローカルベクトル検索（numpy, 数千件なら十分）
  - 図依存質問のエスケープ（LLMに渡さない安全設計＝報告書の要）
  - GPU機の /embed と /chat を中継
  - 静的UI(index.html)を配信

起動:
  pip install fastapi uvicorn requests numpy
  GPU_URL=http://192.168.0.20:8900 python app.py    # http://localhost:8000
"""
import os, json, re, requests, numpy as np
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

DATA = Path(os.environ.get("DATA_DIR", "../data"))
GPU_URL = os.environ.get("GPU_URL", "http://localhost:8900")
TOPK = int(os.environ.get("TOPK", "4"))

app = FastAPI(title="Rika Tutor (Mac orchestrator)")

# ---- インデックス読み込み ----
VECS=None; CHUNKS=[]; GLOSS={}
def load():
    global VECS,CHUNKS,GLOSS
    idx=DATA/"index"/"index.npz"; ch=DATA/"index"/"chunks.jsonl"
    if idx.exists(): VECS=np.load(idx)["vectors"]
    if ch.exists(): CHUNKS=[json.loads(l) for l in open(ch,encoding="utf-8") if l.strip()]
    gl=DATA/"glossary_links.json"
    if gl.exists(): GLOSS=json.load(open(gl,encoding="utf-8"))
    print(f"[load] chunks={len(CHUNKS)} vecs={None if VECS is None else VECS.shape}")
load()

FIG_PAT=re.compile(r"図[0-9０-９]+|グラフ|右の図|下の図|次の図|表[0-9０-９]*")

class AskReq(BaseModel):
    question: str
    unit: str | None = None       # 単元でフィルタ（誤ヒット防止）
    misconception: str | None = None

def embed_query(text):
    r=requests.post(f"{GPU_URL}/embed", json={"texts":[text],"is_query":True}, timeout=60)
    r.raise_for_status()
    return np.array(r.json()["vectors"][0], dtype=np.float32)

def search(qvec, unit=None, k=TOPK):
    if VECS is None or not len(CHUNKS): return []
    mask=np.ones(len(CHUNKS), dtype=bool)
    if unit:
        mask=np.array([c.get("unit")==unit for c in CHUNKS])
    sims=VECS@qvec  # 正規化済みなのでコサイン=内積
    sims=np.where(mask, sims, -1)
    idx=np.argsort(-sims)[:k]
    return [(CHUNKS[i], float(sims[i])) for i in idx if sims[i]>0]

@app.post("/ask")
def ask(req: AskReq):
    q=req.question.strip()

    # 1) 図依存の質問は LLM に渡さず先生へ誘導（安全設計）
    if FIG_PAT.search(q):
        return {"mode":"figure_escape",
                "answer":"この質問は図やグラフの読み取りがふくまれています。"
                         "図はAIが読みまちがえることがあるので、先生に聞いてね。",
                "hits":[]}

    # 2) 検索
    try:
        qvec=embed_query(q)
    except Exception as e:
        return {"mode":"error","answer":f"埋め込みサーバに接続できません: {e}","hits":[]}
    hits=search(qvec, unit=req.unit)

    # 3) ヒットが弱すぎる＝教材外 → 誘導
    if not hits or hits[0][1] < 0.35:
        return {"mode":"out_of_scope",
                "answer":"教科書のはんいの外みたい。先生に聞いてみよう。",
                "hits":[{"path":h[0]["path"],"score":round(h[1],3)} for h in hits]}

    # 4) 図依存の問題チャンクが上位に来た場合もエスケープ
    if hits[0][0].get("requires_figure"):
        return {"mode":"figure_escape",
                "answer":"この内容は図を見ないと説明できません。先生に聞いてね。",
                "hits":[{"path":hits[0][0]["path"]}]}

    # 5) LLMで解説生成
    ctx=[h[0]["text"] for h in hits]
    try:
        r=requests.post(f"{GPU_URL}/chat", json={
            "question":q, "context_chunks":ctx, "misconception":req.misconception
        }, timeout=180)
        r.raise_for_status()
        ans=r.json()["answer"]
    except Exception as e:
        return {"mode":"error","answer":f"LLMサーバに接続できません: {e}","hits":[]}

    # 6) 関連用語（索引リンク）を添える
    related=set()
    for h in hits:
        for t in GLOSS.get("chunk_to_terms",{}).get(h[0]["chunk_id"],[]):
            related.add(t)

    return {"mode":"answer","answer":ans,
            "hits":[{"path":h[0]["path"],"score":round(h[1],3),"kind":h[0]["kind"]} for h in hits],
            "related_terms":sorted(related)}

@app.get("/units")
def units():
    return {"units": sorted(set(c.get("unit","") for c in CHUNKS if c.get("unit")))}

@app.get("/health")
def health():
    try:
        g=requests.get(f"{GPU_URL}/health",timeout=5).json()
    except Exception as e:
        g={"error":str(e)}
    return {"chunks":len(CHUNKS),"gpu":g}

# ---- UI 配信 ----
UI=Path(__file__).parent/"static"
if UI.exists():
    app.mount("/static", StaticFiles(directory=UI), name="static")

@app.get("/", response_class=HTMLResponse)
def index():
    f=UI/"index.html"
    return f.read_text(encoding="utf-8") if f.exists() else "<h1>UI未配置</h1>"

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
