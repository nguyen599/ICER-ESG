"""External benchmarks in the ESG-CID format (Section 5.1): parse PDFs (text layer), chunk each page into
2,048-character windows with 512-character overlap, and build requirement tables.

Usage:
  python -I scripts/data/prep_ext.py mmesg-links SRC_REPO OUT_LINKS_JSON         # extract the 45 document URLs
  python -I scripts/data/prep_ext.py build BENCH SRC_DIR OUT_DIR                  # BENCH: mmesg | mmlb | climr
Writes OUT_DIR/corpus/{BENCH}.parquet, OUT_DIR/reqs.parquet (appended per bench) and
OUT_DIR/units_{BENCH}.json (decomposition units: question or definition).
"""
import ast
import glob
import json
import os
import re
import sys

import pandas as pd

WS = re.compile(r'\s+')


def chunk_page(text, size=2048, overlap=512):
    t = WS.sub(' ', text).strip()
    if not t:
        return []
    out, i = [], 0
    while True:
        out.append(t[i:i + size])
        if i + size >= len(t):
            break
        i += size - overlap
    return out


def parse_pdf(path):
    import fitz
    doc = fitz.open(path)
    pages = [p.get_text(sort=True) for p in doc]
    doc.close()
    return pages


def pdf_sections(files, npages, max_level=2):
    """PDF tier: section of every page from the PDF outline (bookmarks), levels <= max_level."""
    import fitz
    rows = []
    for rep, path in sorted(files.items()):
        if rep not in npages:
            continue
        try:
            doc = fitz.open(path)
            toc = [(lvl, t.strip(), pg - 1) for lvl, t, pg in doc.get_toc(simple=True) if lvl <= max_level and pg >= 1 and t.strip()]
            doc.close()
        except Exception:  # noqa: BLE001
            toc = []
        toc.sort(key=lambda x: x[2])
        j, cur = 0, ''
        for p in range(npages[rep]):
            while j < len(toc) and toc[j][2] <= p:
                cur = toc[j][1]
                j += 1
            rows.append((rep, p, cur, 'pdf' if toc else ''))
    return pd.DataFrame(rows, columns=['report', 'page', 'section', 'source'])


def build_corpus(name, files):
    """files: dict report -> pdf path. Returns chunk table and page counts."""
    rows, npages = [], {}
    for rep, path in sorted(files.items()):
        try:
            pages = parse_pdf(path)
        except Exception as e:  # noqa: BLE001
            print('parse failed', rep, str(e)[:100])
            continue
        npages[rep] = len(pages)
        for p, t in enumerate(pages):
            for ch in chunk_page(t):
                rows.append((rep, p, ch))
    c = pd.DataFrame(rows, columns=['report', 'page', 'text'])
    c['n_char'] = c.text.str.len()
    c['is_index'] = False
    c['uid'] = [f'{name}:{i}' for i in range(len(c))]
    return c[['uid', 'report', 'page', 'text', 'n_char', 'is_index']], npages


def runs_count(pages):
    s = sorted(set(pages))
    return sum(1 for i, p in enumerate(s) if i == 0 or p != s[i - 1] + 1)


def req_rows(name, items):
    """items: list of dict(report, qid, question, gold (0-based page list), answer, answer_format, unit)."""
    rows = []
    for i, x in enumerate(items):
        g = sorted(set(x['gold']))
        rows.append(dict(rid=f'{name}_{i}', corpus=name, split=name, query_id=x['qid'], report=x['report'], standard_id=x['qid'],
                         title=x['question'], std_key='', mtopic='', unit=x['unit'], gold_pages=' '.join(map(str, g)),
                         n_gold=len(g), delta=runs_count(g) if g else 0, topic=x.get('topic', ''), index_only=False,
                         answer=x.get('answer', ''), answer_format=x.get('answer_format', ''),
                         evidence_sources=x.get('evidence_sources', '')))
    return pd.DataFrame(rows)


def mmesg_links(repo, out_json):
    import fitz
    doc = fitz.open(os.path.join(repo, 'dataset', 'ESG_source.pdf'))
    links = {}
    for page in doc:
        words = page.get_text('words')
        for ln in page.get_links():
            if not ln.get('uri'):
                continue
            r = ln['from']
            txt = ' '.join(w[4] for w in words if r.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)))
            links[txt.strip()] = ln['uri']
    json.dump(links, open(out_json, 'w'), indent=1)
    print(len(links), 'links')


def match_doc(name, files):
    """Map a benchmark doc_id to a downloaded file by normalized name."""
    def norm(s):
        return re.sub(r'[^a-z0-9]', '', s.lower().replace('.pdf', ''))
    n = norm(name)
    for k, v in files.items():
        if norm(k) == n:
            return k
    for k, v in files.items():
        if n[:25] and (norm(k).startswith(n[:25]) or n.startswith(norm(k)[:25])):
            return k
    return None


def build(bench, src, out):
    os.makedirs(f'{out}/corpus', exist_ok=True)
    if bench in ('mmesg', 'mmlb'):
        if bench == 'mmesg':
            qa = json.load(open(os.path.join(src, 'samples.json')))
            pdfs = {os.path.basename(p): p for p in glob.glob(os.path.join(src, 'pdfs', '*.pdf'))}
        else:
            qa = pd.read_parquet(glob.glob(os.path.join(src, 'data', '*.parquet'))[0]).to_dict('records')
            pdfs = {os.path.basename(p): p for p in glob.glob(os.path.join(src, '**', '*.pdf'), recursive=True)}
        docmap = {}
        for x in qa:
            d = x['doc_id']
            if d not in docmap:
                docmap[d] = match_doc(d, pdfs)
        files = {d: pdfs[k] for d, k in docmap.items() if k}
        print(bench, len(docmap), 'documents,', len(files), 'found')
        c, npages = build_corpus(bench, files)
        items = []
        for i, x in enumerate(qa):
            if x['doc_id'] not in npages:
                continue
            ev = ast.literal_eval(x['evidence_pages']) if isinstance(x['evidence_pages'], str) else list(x['evidence_pages'])
            gold = [int(p) - 1 for p in ev if 1 <= int(p) <= npages[x['doc_id']]]  # 1-based -> 0-based
            items.append(dict(report=x['doc_id'], qid=f'q{i}', question=x['question'], gold=gold, answer=str(x['answer']),
                              answer_format=x.get('answer_format', ''), evidence_sources=str(x.get('evidence_sources', '')),
                              unit=f'Q|{bench}|q{i}', topic=x.get('doc_type', '')))
        units = {it['unit']: dict(identifier='', title=it['question'],
                                  standard_text='(No standard text is available; use the question.)') for it in items}
    else:  # ClimRetrieve
        base = pd.read_excel(glob.glob(os.path.join(src, 'Expert-Annotated*', 'ClimRetrieve_base.xlsx'))[0])
        defs = pd.read_excel(glob.glob(os.path.join(src, 'Expert-Annotated*', 'Core_Questions_with_Explanations.xlsx'))[0])
        pdfs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(src, 'Reports', '*.pdf'))}
        core = base[base['Core 16 Question'].astype(str).str.lower().isin(['1', '1.0', 'true', 'yes'])] if 'Core 16 Question' in base else base
        core = core.assign(Page=pd.to_numeric(core.Page, errors='coerce'))
        docs = sorted(core.Document.astype(str).unique())
        files = {}
        for d in docs:
            k = match_doc(d, {kk: kk for kk in pdfs})
            if k:
                files[d] = pdfs[k]
        print('climr', len(docs), 'documents,', len(files), 'found')
        c, npages = build_corpus('climr', files)
        # page base: locate each relevant sentence in the parsed pages and take the most common offset
        ptext = {(r, p): WS.sub(' ', ' '.join(g.text)).lower() for (r, p), g in c.groupby(['report', 'page'])}
        offs = []
        for x in core.itertuples():
            rel = WS.sub(' ', str(x.Relevant)).lower()[:60]
            if len(rel) < 30 or x.Document not in npages:
                continue
            hits = [p for p in range(npages[x.Document]) if rel in ptext.get((x.Document, p), '')]
            if len(hits) == 1 and pd.notna(x.Page):
                offs.append(hits[0] - int(x.Page))
        off = pd.Series(offs).mode().iloc[0] if offs else -1
        print('climr page offset', off, 'from', len(offs), 'matches')
        dmap = {str(r.question).strip(): (str(r['Refined Definition']) if pd.notna(r.get('Refined Definition')) else str(r.Definition))
                for _, r in defs.iterrows()}
        items = []
        good = core[pd.to_numeric(core['Source Relevance Score'], errors='coerce') >= 2]
        for (d, q), g in good.groupby(['Document', 'Question']):
            if d not in npages:
                continue
            gold = [int(p) + off for p in g.Page.dropna() if 0 <= int(p) + off < npages[d]]
            if not gold:
                continue
            qid = f'cq{sorted(core.Question.unique()).index(q)}'
            items.append(dict(report=d, qid=qid, question=str(q).strip(), gold=gold, unit=f'Q|climr|{qid}',
                              definition=dmap.get(str(q).strip(), '')))
        units = {}
        for it in items:
            units[it['unit']] = dict(identifier='', title=it['question'],
                                     standard_text='(No standard text is available; use the question.)')
            units[it['unit'] + '|def'] = dict(identifier='', title=it['question'],
                                              standard_text=it['definition'] or '(No definition is available.)')
    c.to_parquet(f'{out}/corpus/{bench}.parquet', index=False)
    os.makedirs(f'{out}/sections', exist_ok=True)
    ps = pdf_sections(files, npages)
    ps.to_parquet(f'{out}/sections/{bench}_pages_pdf.parquet', index=False)
    print(bench, 'pdf outline for', ps[ps.source == 'pdf'].report.nunique(), 'of', len(npages), 'documents')
    rq = req_rows(bench, items)
    path = f'{out}/reqs.parquet'
    if os.path.exists(path):
        old = pd.read_parquet(path)
        rq = pd.concat([old[old.corpus != bench], rq], ignore_index=True)
    rq.to_parquet(path, index=False)
    json.dump(units, open(f'{out}/units_{bench}.json', 'w'), indent=1)
    sub = rq[rq.corpus == bench]
    print(bench, 'chunks', len(c), 'docs', len(npages), 'pages/doc', round(sum(npages.values()) / max(1, len(npages)), 1),
          'questions', len(sub), 'with evidence', int((sub.n_gold > 0).sum()), 'cross-page', int((sub.n_gold > 1).sum()))
    json.dump(dict(docs=len(npages), pages_per_doc=sum(npages.values()) / max(1, len(npages)), chunks=len(c),
                   questions=len(sub), with_evidence=int((sub.n_gold > 0).sum())), open(f'{out}/stats_{bench}.json', 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'mmesg-links':
        mmesg_links(sys.argv[2], sys.argv[3])
    else:
        build(sys.argv[2], sys.argv[3], sys.argv[4])
