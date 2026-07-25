#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mac側・軽量。付録索引(用語リスト) と 本文チャンク中の出現を突合して相互リンクを作る。
表記ゆれは GPU機の /embed を使った類似度で候補提示（任意）。

索引ファイルは 1行1語 の txt か、{"term":..,"reading":..} のjsonl。
今回は簡易に、解答/問題チャンクから拾える重要語（太字語がまだ無い段階の代替）として
索引txtを与える運用にする。

使い方:
  python build_glossary_links.py --glossary ../data/glossary.txt \
      --chunks ../data/index/chunks.jsonl --out ../data/glossary_links.json
"""
import argparse, json, re
from pathlib import Path
from collections import defaultdict

def load_glossary(p):
    terms=[]
    for l in open(p, encoding="utf-8"):
        l=l.strip()
        if not l: continue
        if l.startswith("{"):
            o=json.loads(l); terms.append(o["term"])
        else:
            terms.append(l)
    # 長い語から先にマッチ（部分被り防止）
    return sorted(set(terms), key=len, reverse=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--glossary", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", default="../data/glossary_links.json")
    a=ap.parse_args()

    terms=load_glossary(a.glossary)
    chunks=[json.loads(l) for l in open(a.chunks,encoding="utf-8") if l.strip()]

    # term -> 出現chunk_id一覧 / chunk_id -> 含む用語一覧
    term_to_chunks=defaultdict(list)
    chunk_to_terms=defaultdict(list)
    for c in chunks:
        text=c["text"]
        for t in terms:
            if t and t in text:
                term_to_chunks[t].append(c["chunk_id"])
                chunk_to_terms[c["chunk_id"]].append(t)

    result={
        "term_to_chunks": {k:sorted(set(v)) for k,v in term_to_chunks.items()},
        "chunk_to_terms": {k:sorted(set(v)) for k,v in chunk_to_terms.items()},
        "orphan_terms": [t for t in terms if t not in term_to_chunks],  # 本文に出ない索引語
    }
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    json.dump(result, open(a.out,"w",encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"リンク済み用語 {len(term_to_chunks)} / 未出現 {len(result['orphan_terms'])}")
    print(f"保存: {a.out}")

if __name__=="__main__":
    main()
