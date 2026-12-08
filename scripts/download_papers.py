"""Download ~20 short, open-access arXiv papers across varied ML topics into papers/.

Usage: python scripts/download_papers.py [--max-pages 14]
Writes data/papers.csv (paper_id, arxiv_id, topic, title, pages, url).
"""
import argparse
import csv
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf as fitz
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from papertrail import config  # noqa: E402

TOPICS = [
    ("dysarthric-asr", 'abs:"dysarthric speech recognition" AND abs:UASpeech'),
    ("dysarthric-reconstruction", 'abs:"dysarthric speech" AND (abs:reconstruction OR abs:"voice conversion")'),
    ("dysarthria-severity", 'abs:dysarthria AND abs:severity AND abs:classification'),
    ("speech-enhancement", 'ti:"speech enhancement" AND abs:PESQ'),
    ("keyword-spotting", 'ti:"keyword spotting" AND abs:"Speech Commands"'),
    ("text-to-speech", 'ti:"text-to-speech" AND abs:MOS'),
    ("sentiment", 'ti:sentiment AND abs:SST-2'),
    ("ner", 'ti:"named entity recognition" AND abs:CoNLL'),
    ("machine-translation", 'ti:"low-resource" AND ti:translation AND abs:BLEU'),
    ("image-classification", 'ti:"vision transformer" AND abs:ImageNet AND abs:accuracy'),
    ("object-detection", 'ti:"object detection" AND abs:COCO AND abs:AP'),
    ("medical-segmentation", 'ti:segmentation AND abs:Dice AND abs:medical'),
    ("skin-lesion", 'ti:"skin lesion" AND abs:ISIC'),
    ("ts-forecasting", 'ti:forecasting AND abs:"time series" AND abs:ETTh1'),
    ("ts-anomaly", 'ti:"anomaly detection" AND abs:"time series" AND abs:SMD'),
    ("gnn", 'ti:graph AND abs:"node classification" AND abs:Cora'),
    ("recsys", 'ti:recommendation AND abs:MovieLens AND abs:NDCG'),
    ("eeg-emotion", 'abs:EEG AND abs:emotion AND abs:SEED'),
    ("har", 'ti:"activity recognition" AND abs:wearable AND abs:accuracy'),
    ("qa-rag", 'ti:"retrieval-augmented" AND abs:"Natural Questions" AND abs:"exact match"'),
]

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
UA = {"User-Agent": "PaperTrail-research-tool/0.1"}


def search(query: str, n: int = 8):
    r = requests.get(API, params={"search_query": query, "max_results": n, "sortBy": "relevance"}, headers=UA, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1]
        title = re.sub(r"\s+", " ", e.find("a:title", NS).text).strip()
        yield aid, title


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=14)
    args = ap.parse_args()
    rows = []
    for topic, q in TOPICS:
        pid = topic
        out = config.PAPERS_DIR / f"{pid}.pdf"
        got = None
        for aid, title in search(q):
            time.sleep(3)  # arXiv asks for >=3 s between requests
            url = f"https://arxiv.org/pdf/{aid}"
            try:
                r = requests.get(url, headers=UA, timeout=120)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    continue
                doc = fitz.open(stream=r.content, filetype="pdf")
                n = doc.page_count
                doc.close()
            except Exception as e:
                print(f"  skip {aid}: {e}")
                continue
            if n > args.max_pages:
                print(f"  skip {aid}: {n} pages")
                continue
            out.write_bytes(r.content)
            got = {"paper_id": pid, "arxiv_id": aid, "topic": topic, "title": title, "pages": n, "url": f"https://arxiv.org/abs/{aid}"}
            break
        if got:
            rows.append(got)
            print(f"OK  {pid:28s} {got['arxiv_id']:14s} {got['pages']:>2}p  {got['title'][:70]}")
        else:
            print(f"--  {pid}: no suitable paper found")
        time.sleep(3)
    with open(config.CATALOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["paper_id", "arxiv_id", "topic", "title", "pages", "url"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} papers in {config.PAPERS_DIR}")


if __name__ == "__main__":
    main()
