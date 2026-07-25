#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU機で動かす計算バックエンド。
  /embed : テキスト配列 -> 埋め込みベクトル配列 (bge-m3, 多言語・日本語強い)
  /chat  : 教材チャンクを文脈に、ローカルLLMで解説を生成 (Qwen2.5-7B-Instruct 等)

前提: Nvidia GPU + CUDA。Mac からは同一LAN内のこのサーバへHTTPで叩く。

起動:
  pip install fastapi uvicorn "sentence-transformers>=3" torch transformers accelerate
  python server.py            # 0.0.0.0:8900 で待受
  # LLMを変える場合は環境変数 LLM_MODEL で指定
"""
import os, torch
from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
LLM_MODEL   = os.environ.get("LLM_MODEL",   "Qwen/Qwen2.5-7B-Instruct")
PORT        = int(os.environ.get("PORT", "8900"))

app = FastAPI(title="Rika Tutor GPU Backend")

print(f"[load] embed = {EMBED_MODEL}")
embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")

# ---- LLM は遅延ロード（起動を軽く） ----
_llm = {"tok": None, "model": None}
def get_llm():
    if _llm["model"] is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print(f"[load] llm = {LLM_MODEL}")
        _llm["tok"] = AutoTokenizer.from_pretrained(LLM_MODEL)
        _llm["model"] = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL, torch_dtype="auto", device_map="auto")
    return _llm["tok"], _llm["model"]

# ================= 埋め込み =================
class EmbedReq(BaseModel):
    texts: List[str]
    # bge-m3 は検索クエリに接頭辞を付けると精度が上がる場合がある
    is_query: bool = False

@app.post("/embed")
def embed(req: EmbedReq):
    texts = req.texts
    vecs = embedder.encode(texts, normalize_embeddings=True, batch_size=32)
    return {"vectors": [v.tolist() for v in vecs], "dim": len(vecs[0]) if len(vecs) else 0}

# ================= 解説生成 =================
SYSTEM_PROMPT = """あなたは中学受験の理科を教える、やさしく正確な家庭教師です。
以下の【教材抜粋】だけを根拠に、小学5年生にわかるように説明してください。

厳守事項:
- 【教材抜粋】に書かれていないことは答えず「その内容は先生に聞いてね」と言う。
- 答えを丸ごと与えず、理解に必要な要点を1〜2文で示し、身近な例で補う。
- 図・グラフの読み取りが必要な質問には推測で答えず、先生に聞くよう促す。
- 断定しすぎず、まちがっているかもと思ったら先生に確認するよう添える。"""

class ChatReq(BaseModel):
    question: str
    context_chunks: List[str]      # Mac側の検索で選ばれた教材チャンク
    misconception: Optional[str] = None   # 誤概念ID（前回の診断設計と接続）
    max_new_tokens: int = 300

@app.post("/chat")
def chat(req: ChatReq):
    tok, model = get_llm()
    context = "\n---\n".join(req.context_chunks) if req.context_chunks else "(該当なし)"
    hint = f"\nこの生徒はおそらく「{req.misconception}」でつまずいています。そこを重点的に。" if req.misconception else ""
    user = f"""【教材抜粋】
{context}

【生徒の質問】
{req.question}{hint}"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=req.max_new_tokens,
                         do_sample=True, temperature=0.3, top_p=0.9)
    gen = out[0][inputs.input_ids.shape[1]:]
    answer = tok.decode(gen, skip_special_tokens=True).strip()
    return {"answer": answer, "used_chunks": len(req.context_chunks)}

@app.get("/health")
def health():
    return {"ok": True, "embed_model": EMBED_MODEL, "llm_model": LLM_MODEL,
            "cuda": torch.cuda.is_available()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
