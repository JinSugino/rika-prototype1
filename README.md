# 理科チューター試作（GTX 1060 6GB 対応・2台構成）

環境: API非導入 / GPU機=デスクトップ(NVIDIA GTX 1060 6GB, Pascal) / メインMac M2 8GB。

```
[Mac M2 8GB] UI・検索・索引          [GPU機 GTX1060 6GB]
  app.py (:8000) ───HTTP───▶  embed_server.py (:8900)  埋め込み bge-m3
  static/index.html                (LLMは後日: chat_server_llamacpp.py :8902)
  data/index/*  ローカルベクトル
```

## GTX 1060 で気にすべきこと（重要）
GTX 1060(6GB, Pascal, Compute 6.1)は現代LLM推論に不利:
- VRAM 6GB → 7BのFP16(約14GB)は載らない
- bf16非対応・Flash Attention非対応 → transformersのFP16推論が非効率/不安定

そこで役割を分ける:
- 埋め込み(bge-m3)は軽く、6GBで問題なく動く → embed_server.py
- 解説LLMはまず載せない。検索した教材原文を整形して返す「雛形モード」で骨格を完成
- LLMを足すときは llama.cpp + GGUF Q4 で(transformers不可)。3B級推奨、7BはQ4でギリギリ

---

## フェーズC（まず これ）: LLMなしで骨格を立ち上げる

### 1. GPU機 — 埋め込みサーバ
```
cd gpu_server
pip install fastapi uvicorn "sentence-transformers>=3" torch
python embed_server.py          # :8900 初回は bge-m3 DL(約2GB)
```
http://<GPU機IP>:8900/health が cuda:true と vram を返せばOK。

### 2. Mac — インデックス作成・UI起動
```
cd mac_app
pip install fastapi uvicorn requests numpy

python build_index.py \
    --answers ../data/combined_answers.jsonl \
    --questions ../data/combined_questions.jsonl \
    --gpu http://<GPU機IP>:8900 --out ../data/index

python build_glossary_links.py \
    --glossary ../data/glossary_sample.txt \
    --chunks ../data/index/chunks.jsonl \
    --out ../data/glossary_links.json

# CHAT_URL を設定しない = 雛形モード（LLMなし）
EMBED_URL=http://<GPU機IP>:8900 DATA_DIR=../data python app.py
```
ブラウザ http://localhost:8000 。ヘッダに「LLM:雛形」と出れば骨格モード。

この状態で動くこと（このマシンで検証済み・実データtext1）:
- 234チャンク化、索引14語リンク
- 質問→教材検索→教材原文を整形して回答（生成しないので誤り混入なし＝mode:template）
- 図依存の質問はLLM/雛形に渡さず先生へ誘導（figure_escape）
- 教材外は誘導（out_of_scope）

---

## フェーズA（後日）: llama.cpp で解説LLMを足す

### 3. GPU機で llama.cpp サーバを起動
```
# 3B Q4 を全部GPUに(6GBに収まる・快適):
./llama-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf \
    --host 0.0.0.0 --port 8901 -ngl 999 -c 4096
# 7B Q4 を試すなら(約4.5GB, ギリギリ・遅い):
# ./llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf --port 8901 -ngl 20 -c 4096

cd gpu_server
pip install fastapi uvicorn requests
LLAMA_URL=http://localhost:8901 python chat_server_llamacpp.py   # :8902
```

### 4. Mac側で CHAT_URL を指定して再起動
```
EMBED_URL=http://<GPU機IP>:8900 \
CHAT_URL=http://<GPU機IP>:8902 \
DATA_DIR=../data python app.py
```
ヘッダが「LLM:有」に変わり、mode:answer で生成解説が返る。
LLMが落ちても自動で雛形回答にフォールバックする設計。

---

## しきい値チューニング
SCORE_MIN(既定0.35)は教材外判定の境界。実bge-m3では0.35が厳しすぎる場合があるので、
最初の数十質問で「本当は答えられるのにout_of_scope」が出たら0.25前後へ:
```
SCORE_MIN=0.25 EMBED_URL=... python app.py
```

## 8GB Mac の注意
Mac側はLLMも埋め込みも動かさないのでメモリは余裕。ベクトルDBはnpz(数MB)。
数万件超で faiss か sqlite-vss へ移行。
