"""Chunk lengths in tokens of the reader's tokenizer, for the token budget B (Section 5.3).

Usage: python -I scripts/indexing/count_tokens.py OUT --tokenizer QWEN35_CHECKPOINT [--corpora tune,test_gri,test_esrs]
       [--dst tokens_qwen35_all.parquet]
Counts the tokens of every chunk text of OUT/corpus/{corpus}.parquet without special tokens
(transformers AutoTokenizer, add_special_tokens=False) and writes OUT/{dst} with the columns uid, corpus, n_char,
ntok. It loads only the tokenizer files of the checkpoint, not its weights, and runs on a CPU.
The paper's files are tokens_qwen35.parquet (--corpora test_gri,test_esrs), used for the test splits, and
tokens_qwen35_all.parquet (with the tuning split), used for tuning; pass either to --tok-file of run_select.py,
reretrieve.py, llm_baselines.py and raptor.py. Without --tok-file those scripts count characters / 4.
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--tokenizer', required=True, help='path or hub id of the reader checkpoint (Qwen3.5-9B)')
    ap.add_argument('--corpora', default='tune,test_gri,test_esrs')
    ap.add_argument('--dst', default='tokens_qwen35_all.parquet')
    ap.add_argument('--batch', type=int, default=2048)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    parts = []
    for c in a.corpora.split(','):
        d = pd.read_parquet(os.path.join(a.out, 'corpus', f'{c}.parquet'))
        texts = d.text.tolist()
        n = []
        for i in range(0, len(texts), a.batch):
            n += [len(x) for x in tok(texts[i:i + a.batch], add_special_tokens=False).input_ids]
        parts.append(pd.DataFrame(dict(uid=d.uid, corpus=c, n_char=d.n_char, ntok=n)))
        print(f'{c}: {len(d)} chunks, {sum(n) / max(1, d.n_char.sum() / 4):.3f} tokens per characters / 4', flush=True)
    pd.concat(parts).to_parquet(os.path.join(a.out, a.dst), index=False)
    print('wrote', os.path.join(a.out, a.dst))


if __name__ == '__main__':
    main()
