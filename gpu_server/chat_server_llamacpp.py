#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【後日フェーズA用】GTX 1060 6GB で解説LLMを足すためのサーバ。
transformers ではなく llama.cpp を使う。理由:
  - GTX 1060(Pascal)は bf16非対応・Flash Attention非対応で、
    transformersのFP16推論は不安定/非効率。
  - llama.cpp は GGUF量子化(Q4)で 3B〜7B を 6GB に載せられ、Pascalでも安定。

前提: 別プロセスで llama.cpp のサーバを起動しておく（OpenAI互換API）。
  # 例: 3B Q4 をGPUに全載せ（6GBに収まる）
  ./llama-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf \
      --host 0.0.0.0 --port 8901 -ngl 999 -c 4096
  # 7B を試す場合は Q4_K_M で約4.5GB。-ngl を減らして一部CPUに逃がす手も:
  # ./llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf --port 8901 -ngl 20 -c 4096

このラッパは Mac の app.py が期待する /chat 形式に合わせて llama.cpp を中継する。

起動:
  pip install fastapi uvicorn requests
  LLAMA_URL=http://localhost:8901 python chat_server_llamacpp.py   # :8902
"""
import os, requests
from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel

LLAMA_URL = os.environ.get("LLAMA_URL", "http://localhost:8901")
PORT      = int(os.environ.get("PORT", "8902"))

app = FastAPI(title="Rika Tutor Chat (llama.cpp bridge)")

SYSTEM_PROMPT = """あなたは中学受験の理科を教える、やさしく正確な家庭教師です。
以下の【教材抜粋】だけを根拠に、小学5年生にわかるように説明してください。

厳守事項:
- 【教材抜粋】に書かれていないことは答えず「その内容は先生に聞いてね」と言う。
- 答えを丸ごと与えず、理解に必要な要点を1〜2文で示し、身近な例で補う。
- 図・グラフの読み取りが必要な質問には推測で答えず、先生に聞くよう促す。
- 断定しすぎず、まちがっているかもと思ったら先生に確認するよう添える。"""

class ChatReq(BaseModel):
    question: str
    context_chunks: List[str]
    misconception: Optional[str] = None
    max_new_tokens: int = 300

@app.post("/chat")
def chat(req: ChatReq):
    context = "\n---\n".join(req.context_chunks) if req.context_chunks else "(該当なし)"
    hint = f"\nこの生徒はおそらく「{req.misconception}」でつまずいています。そこを重点的に。" if req.misconception else ""
    user = f"【教材抜粋】\n{context}\n\n【生徒の質問】\n{req.question}{hint}"
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": 0.3, "top_p": 0.9,
        "max_tokens": req.max_new_tokens, "stream": False,
    }
    try:
        r = requests.post(f"{LLAMA_URL}/v1/chat/completions", json=payload, timeout=300)
        r.raise_for_status()
        answer = r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return {"answer": f"LLM(llama.cpp)への接続に失敗: {e}", "used_chunks": len(req.context_chunks)}
    return {"answer": answer, "used_chunks": len(req.context_chunks)}

@app.get("/health")
def health():
    try:
        requests.get(f"{LLAMA_URL}/health", timeout=5)
        up = True
    except Exception:
        up = False
    return {"ok": True, "llama_cpp_up": up, "llama_url": LLAMA_URL}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
