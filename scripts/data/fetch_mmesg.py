"""Download the MMESGBench source PDFs listed in mmesg_links.json into PDF_DIR, named by doc_id.
Usage: python -I scripts/data/fetch_mmesg.py LINKS_JSON SAMPLES_JSON PDF_DIR"""
import json
import os
import re
import subprocess
import sys

links = json.load(open(sys.argv[1]))
docs = sorted({x['doc_id'] for x in json.load(open(sys.argv[2]))})
out = sys.argv[3]
os.makedirs(out, exist_ok=True)


def norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower().replace('.pdf', ''))


ok = 0
for d in docs:
    url = next((u for k, u in links.items() if norm(k) == norm(d)), None)
    if url is None:
        url = next((u for k, u in links.items() if norm(d) in norm(k) or norm(k) in norm(d)), None)
    dst = os.path.join(out, d if d.lower().endswith('.pdf') else d + '.pdf')
    if url is None:
        print('NO LINK', d)
        continue
    if not os.path.exists(dst):
        subprocess.run(['curl', '-sSL', '--max-time', '300', '-A', 'Mozilla/5.0 (research download)', '-o', dst, url])
    good = os.path.exists(dst) and open(dst, 'rb').read(5) == b'%PDF-'
    ok += good
    if not good:
        print('NOT PDF', d, url[:100])
print(ok, 'of', len(docs), 'PDFs')
