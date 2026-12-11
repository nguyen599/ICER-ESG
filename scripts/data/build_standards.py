"""Build the standard text x(q) of every disclosure requirement.

ESRS: Commission Delegated Regulation (EU) 2023/2772, Annex I (Official Journal XHTML).
      Key 'ESRS 2 BP-2' for ESRS 2, 'ESRS E1-6' for topical DRs, 'ESRS E1 SBM-3' for the
      ESRS 2 requirements as specified in a topical standard. Main body only, no application
      requirements.
GRI:  the Standards PDFs (2016 to 2021 versions). Key 'GRI 305-1@2016'. Text from the disclosure
      heading to the first guidance or recommendations block.
Usage: python -I scripts/data/build_standards.py RAW_DIR OUT_JSON   (RAW_DIR has esrs/oj_32023R2772.xhtml, gri/*.pdf)
"""
import html
import json
import os
import re
import sys

import pymupdf

RAW, OUT = sys.argv[1], sys.argv[2]
MAXC = 9000


def clean(s):
    return re.sub(r'\s+', ' ', s).strip()


# ---------------------------------------------------------------- ESRS
def esrs():
    t = open(f'{RAW}/esrs/oj_32023R2772.xhtml', encoding='utf-8', errors='ignore').read()
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    t = clean(t)
    t = re.sub(r'\b([A-Z]{1,3}\d?)\s?[–‑]\s?(\d)', r'\1-\2', t)  # 'GOV–4' -> 'GOV-4'
    t = re.sub(r'(?i)(Disclosure Requirement (?:related to ESRS 2 )?)(BP|GOV|SBM|IRO) (\d)\b', r'\1\2-\3', t)  # 'SBM 3'
    heads = [(m.start(), m.group(1)) for m in
             re.finditer(r'ESRS (1|2|E\d|S\d|G1) [A-Z][A-Z ,\-–]{4,60}? TABLE OF CONTENTS', t)]
    out = {}
    dr = re.compile(r'(?i)Disclosure Requirement (related to ESRS 2 )?((?:[ESG]\d-\d{1,2})|(?:BP|GOV|SBM|IRO)-\d)\b'
                    r'|Minimum disclosure requirement\s*[-–]\s*\w+ (MDR-[PATM])\b')
    for i, (start, std) in enumerate(heads):
        if std == '1':
            continue  # ESRS 1 has no disclosure requirements
        end = heads[i + 1][0] if i + 1 < len(heads) else len(t)
        seg = t[start:end]
        app = re.search(r'Appendix A:? Application Requirements This appendix', seg)
        body = seg[:app.start()] if app else seg
        found = []
        for m in dr.finditer(body):
            nxt = body[m.end():m.end() + 400]
            num = re.search(r'\s\d{1,3}\.\s(?=The |When |In |If |Where |For )', nxt)
            nxt_dr = re.search(r'(?i)Disclosure Requirement (?:related to ESRS 2 )?(?:[ESG]\d-|BP-|GOV-|SBM-|IRO-)'
                               r'|Minimum disclosure requirement', nxt)
            if not num or (nxt_dr and nxt_dr.start() < num.start()):
                continue  # table-of-contents entry or cross-reference
            if re.search(r'(?i)\(see|in accordance with|as required by|referred to in', body[max(0, m.start() - 40):m.start()]):
                continue
            found.append(m)
        for j, m in enumerate(found):
            stop = found[j + 1].start() if j + 1 < len(found) else len(body)
            text = body[m.start():stop]
            text = re.split(r' Appendix [A-D]\b', text)[0]
            code = (m.group(2) or m.group(3)).upper()
            if std == '2':
                key = f'ESRS 2 {code}'
            elif m.group(1) or code.startswith(('BP', 'GOV', 'SBM', 'IRO')):
                key = f'ESRS {std} {code}'
            else:
                key = f'ESRS {code}'
            if key not in out:  # the first body occurrence defines the DR
                out[key] = dict(key=key, standard=f'ESRS {std}', text=text[:MAXC], source='EU 2023/2772 Annex I')
    return out


# ---------------------------------------------------------------- GRI
STOP = re.compile(r'Guidance for Disclosure|Guidance to \d|\bGUIDANCE\b|Reporting recommendations|RECOMMENDATIONS'
                  r'|Background\b(?= )')


def gri():
    out = {}
    for fn in sorted(os.listdir(f'{RAW}/gri')):
        m = re.match(r'GRI_(\d+)_(\d{4})\.pdf$', fn)
        if not m:
            continue
        fam, year = m.group(1), m.group(2)
        doc = pymupdf.open(f'{RAW}/gri/{fn}')
        pages = []
        for pg in doc:
            s = pg.get_text(sort=True)
            s = re.sub(r'\n\s*\d{1,3}\s+GRI \d+:[^\n]*\n', '\n', s)  # running footer
            pages.append(s)
        s = clean('\n'.join(pages))
        heads = [h for h in re.finditer(rf'Disclosure ({fam}-\d{{1,2}}) (?!through|Disclosure)(?=[A-Z])', s)]
        for h in heads:
            did = h.group(1)
            key = f'GRI {did}@{year}'
            if key in out:
                continue
            win = s[h.end():h.end() + 400]
            if not re.search(r'shall report the following|The organization shall|Reporting requirements|REQUIREMENTS', win):
                continue
            nxt = re.search(rf'Disclosure {fam}-(?!{did.split("-")[1]}\b)\d{{1,2}} [A-Z]', s[h.end():])
            body = s[h.start():h.end() + (nxt.start() if nxt else len(s))]
            st = STOP.search(body, 60)
            body = body[:st.start()] if st else body
            body = re.sub(r'\b(Core|Comprehensive)\b', ' ', body)
            out[key] = dict(key=key, standard=f'GRI {fam} {year}', text=clean(body)[:MAXC], source=fn)
    return out


std = {**esrs(), **gri()}
json.dump(std, open(OUT, 'w'), indent=1, ensure_ascii=False)
lens = sorted(len(v['text']) for v in std.values())
print(len(std), 'entries;', sum(k.startswith('ESRS') for k in std), 'ESRS;', sum(k.startswith('GRI') for k in std), 'GRI')
print('length quartiles', [lens[int(q * (len(lens) - 1))] for q in (0, .25, .5, .75, 1)])
