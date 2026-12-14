"""Render a searchable, offline preview of the official training annotations."""
import html
import json
from pathlib import Path
import pyarrow.parquet as pq
from marks import spans,Marker,NAMES,SURFACE

root=Path(__file__).resolve().parents[1]
out=root/'artifacts/deberta_marked'
out.mkdir(exist_ok=True,parents=True)
marker=Marker(root/'.model_cache/deberta-v3-base/spm.model')
rows=pq.read_table(root/'artifacts/modernbert_large/official_train_2159.parquet',columns=['text','model']).to_pylist()
names=dict(zip(NAMES[1:]+SURFACE[1:], '限定词 代词 助动词 介词 连接词 语气词 否定词 缩写 换行 制表符 空格 特殊空白 规范化字符 未知词 字节回退'.split()))
with (out/'preview.html').open('w') as f:
    print('''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>DeBERTa 标注预览</title>
<style>body{margin:auto;max-width:840px;padding:20px;font:16px/1.85 system-ui;color:#193047}header{position:sticky;top:0;background:white;padding:10px 0;border-bottom:1px solid #ddd}mark{padding:1px 2px;background:#e0ebf8;color:inherit;border-radius:4px}mark.connective{background:#abebd3}mark.stance{background:#ffe099}mark.surface{background:#ffbfc7}article{padding:20px 0;border-bottom:1px solid #ddd}input{padding:7px;width:75%}small{color:#526478}</style>
<header><b>DeBERTa · 官方训练集 2,159 条</b><br><mark>功能词等</mark> <mark class=connective>连接词</mark> <mark class=stance>语气词</mark> <mark class=surface>规范化字符</mark><br><input placeholder="筛选模型、原文或标签，如 规范化字符" oninput="for(let a of document.querySelectorAll('article'))a.hidden=!a.dataset.s.includes(this.value.toLowerCase())"></header>
<small>词表规则标注，鼠标悬停查看细类。颜色不代表模型注意力。</small>''',file=f)
    for i,row in enumerate(rows):
        text=row['text']
        marks=sorted(spans(text))
        key=' '.join([row['model'],text]+[names[k] for _,_,k in marks]).lower()
        print(f'<article data-s="{html.escape(key)}"><b>{i+1} · {html.escape(row["model"])}</b><br>',file=f)
        pos=0
        for a,b,k in marks:
            cls='surface' if k in SURFACE else k
            print(html.escape(text[pos:a])+f'<mark class="{cls}" title="{names[k]}">'+html.escape(text[a:b])+'</mark>',end='',file=f)
            pos=b
        print(html.escape(text[pos:])+'</article>',file=f)
