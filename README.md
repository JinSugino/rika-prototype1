# 理科チューター試作（2台構成）

あなたの環境（API非導入・NvidiaGPU計算資源あり・メインMac M2 8GB）で動く最小試作。
報告書の工程2〜6を、外部APIを使わず一気通貫させる。

```
[Mac M2 8GB] UI・検索・索引            [GPU機 Linux+Nvidia] 埋め込み・LLM
  app.py (:8000) ──────HTTP──────▶  server.py (:8900)
  static/index.html                    /embed  (bge-m3)
  data/index/*  ローカルベクトル        /chat   (Qwen2.5-7B-Instruct 等)
```

## なぜこの分担か
8GBのMacにLLMと埋め込みを載せると窒息する。重い推論はGPU機へ全部寄せ、
Macはブラウザに出すUI・ローカルのベクトル検索・索引リンクに徹する。
数千チャンク程度ならMacのnumpy検索で十分速い。

---

## セットアップ

### 1. GPU機（計算バックエンド）
```bash
cd gpu_server
pip install fastapi uvicorn "sentence-transformers>=3" torch transformers accelerate
python server.py          # 0.0.0.0:8900 で待受
# 初回は bge-m3 と Qwen2.5-7B のダウンロードが走る
```
`http://<GPU機IP>:8900/health` が {"ok":true,"cuda":true} を返せばOK。

> LLMを軽くしたい場合: `LLM_MODEL=Qwen/Qwen2.5-3B-Instruct python server.py`
> 日本語特化にするなら ELYZA 系や Llama-3-ELYZA-JP なども差し替え可。

### 2. Mac（UI・検索）
```bash
cd mac_app
pip install fastapi uvicorn requests numpy

# (a) 構造化JSONL -> チャンク -> GPUで埋め込み -> ローカル保存
python build_index.py \
    --answers   ../data/combined_answers.jsonl \
    --questions ../data/combined_questions.jsonl \
    --gpu http://<GPU機IP>:8900 \
    --out ../data/index

# (b) 索引リンク（付録索引の語リストを glossary.txt に1行1語で用意）
python build_glossary_links.py \
    --glossary ../data/glossary.txt \
    --chunks ../data/index/chunks.jsonl \
    --out ../data/glossary_links.json

# (c) UIサーバ起動
GPU_URL=http://<GPU機IP>:8900 DATA_DIR=../data python app.py
```
ブラウザで `http://localhost:8000` を開く。

---

## 動作（安全設計が中心）

質問を投げると app.py が次の順で処理する。

1. 質問文に「図N・グラフ・表」が含まれる → **LLMに渡さず**「先生に聞いてね」（figure_escape）
2. 単元でフィルタしてローカルベクトル検索（bge-m3の埋め込み）
3. 最上位の類似度が低い → 教材外とみなし誘導（out_of_scope）
4. ヒットした問題チャンクが図依存 → やはりエスケープ
5. ここまで通ったものだけ、GPU機の /chat で解説生成
6. 索引リンクから関連用語を添える

図依存の質問がLLMに到達しないことを、UI上のバッジで可視化している。
これは報告書の「図をAIに解釈させない導線」をそのまま実装したもの。

---

## 検証済みの範囲（このマシンで確認）
- 実データ(text1)で 解答136・問題98チャンクに分割、ダミー1件を除外
- 図依存24問を正しく検出
- 図エスケープ／教材外誘導のルーティングが期待どおり動作
  （埋め込みはモックで確認。実際の精度は GPU の bge-m3 に依存）

## 未確認（GPU機が必要）
- bge-m3 による実際の検索精度
- Qwen2.5 等の解説品質
→ GPU機を接続して build_index.py を通した後に要チューニング（類似度しきい値・chunk粒度）。

---

## 8GB Mac での注意
- Mac側はLLMも埋め込みも動かさない設計なのでメモリは問題にならない。
- ベクトルDBはnpz（数千件で数MB）。数万件を超えたら faiss か sqlite-vss に移行。
- ブラウザ・エディタ・app.py 同時起動でも 8GB で収まる。
```
# rika-prototype1
