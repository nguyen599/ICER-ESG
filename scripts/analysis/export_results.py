"""Export per-requirement result files for release: identifiers and numeric metrics only, plus a manifest.

ESG-CID may not be redistributed in modified form, so the exported files hold no text, no gold pages and no
selected chunks: of every result file of run_select.py, reretrieve.py, eval_rank.py, llm_baselines.py or raptor.py,
only the columns rid, report, split, topic and method and the numeric columns (pcov, segcov, complete, red, delta,
n_gold, mrr, ndcg, tokens, ...) are kept. scripts/analysis/main_table.py and report_robustness.py run on the
exported files as on the originals.

Usage: python -I scripts/analysis/export_results.py DST FILE.csv [FILE.csv ...] [--note "..."] [--tok-file TOKENS.parquet]
Writes DST/<file name> and DST/MANIFEST.json (per file: rows, requirements, methods, columns, sha256).
A FILE ending in .csv.gz is read and written gzip-compressed (the larger result files of Section 6.7).
The column `tokens` of the result files is the length of the selected set in characters / 4 unless the run was given
--tok-file. With --tok-file (count_tokens.py output: uid, ntok), files that hold the selection get `qwen_tokens`, the
exact tokenizer count of the selected chunks (each chunk once), which is the value the paper reports.
"""
import argparse
import hashlib
import json
import os

import pandas as pd

IDS = ['rid', 'report', 'split', 'topic', 'method']
NEVER = {'sel', 'text', 'gold_pages', 'pages', 'uids', 'pred', 'answer', 'title', 'query', 'aspects'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dst')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--note', default='')
    ap.add_argument('--tok-file', default='')
    a = ap.parse_args()
    tok = None
    if a.tok_file:
        t = pd.read_parquet(a.tok_file)
        tok = dict(zip(t.uid, t.ntok))
    os.makedirs(a.dst, exist_ok=True)
    man_path = os.path.join(a.dst, 'MANIFEST.json')
    man = json.load(open(man_path)) if os.path.exists(man_path) else {'_note': a.note, 'files': {}}
    if a.note:
        man['_note'] = a.note
    for p in a.files:
        d = pd.read_csv(p)
        if tok is not None and 'sel' in d.columns:
            d['qwen_tokens'] = [sum(tok.get(u, float('nan')) for u in dict.fromkeys(str(s).split()))
                                if isinstance(s, str) else float('nan') for s in d.sel]
        num = [c for c in d.columns if c not in IDS and c not in NEVER and pd.api.types.is_numeric_dtype(d[c])]
        out = d[[c for c in IDS if c in d.columns] + num]
        name = os.path.basename(p)
        dst = os.path.join(a.dst, name)
        # gzip without a timestamp, so that the SHA-256 depends on the content only
        out.to_csv(dst, index=False, compression={'method': 'gzip', 'mtime': 0} if dst.endswith('.gz') else None)
        man['files'][name] = dict(rows=len(out), requirements=int(out.rid.nunique()), methods=sorted(out.method.unique()),
                                  columns=list(out.columns), dropped=[c for c in d.columns if c not in out.columns],
                                  sha256=hashlib.sha256(open(dst, 'rb').read()).hexdigest())
        print(f'{name}: {len(out)} rows, {out.rid.nunique()} requirements, {out.method.nunique()} methods; dropped '
              f'{man["files"][name]["dropped"]}')
    json.dump(man, open(man_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
