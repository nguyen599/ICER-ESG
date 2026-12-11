"""BGE-M3 dense encoder and bge-reranker-v2-m3 cross-encoder (fp16, length-sorted batches)."""
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


def fix_remote_buffers(model):
    """transformers 5 leaves non-persistent buffers of remote-code models (gte 'new-impl') uninitialized:
    rebuild position ids and rotary caches."""
    dt = next(model.parameters()).dtype
    for mod in model.modules():
        b = mod._buffers
        if b.get('position_ids') is not None:
            dev = b['position_ids'].device
            b['position_ids'] = torch.arange(b['position_ids'].numel(), device=dev)
        if b.get('inv_freq') is not None and hasattr(mod, '_set_cos_sin_cache'):
            dev = b['inv_freq'].device
            b['inv_freq'] = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2).float().to(dev) / mod.dim))
            mod._set_cos_sin_cache(int(mod.max_seq_len_cached), dev, dt)
    return model


class Dense:
    def __init__(self, name='BAAI/bge-m3', device='cuda', max_len=1024, pooling='cls', dtype=torch.float16,
                 trust_remote_code=False, append_eos=''):
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
        if pooling == 'last':
            self.tok.padding_side = 'left'
        self.m = AutoModel.from_pretrained(name, torch_dtype=dtype, trust_remote_code=trust_remote_code).to(device).eval()
        if trust_remote_code:
            fix_remote_buffers(self.m)
        self.dev, self.max_len, self.pooling = device, max_len, pooling
        # last-token models such as Qwen3-Embedding pool the end-of-text token; some tokenizer versions do not add it
        self.eos_id = self.tok.convert_tokens_to_ids(append_eos) if append_eos else None

    @torch.inference_mode()
    def encode(self, texts, batch_tokens=16384, prefix=''):
        texts = [prefix + t for t in texts]
        lens = [len(t) for t in texts]
        order = np.argsort(lens)[::-1]
        out = np.zeros((len(texts), self.m.config.hidden_size), dtype=np.float16)
        i = 0
        while i < len(order):
            est = min(self.max_len, lens[order[i]] // 3 + 8)
            bs = max(1, batch_tokens // est)
            idx = order[i:i + bs]
            if self.eos_id is None:
                enc = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.max_len,
                               return_tensors='pt').to(self.dev)
            else:  # truncate to max_len - 1, then end every text with the end-of-text token
                ids = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len - 1)['input_ids']
                enc = self.tok.pad({'input_ids': [x + [self.eos_id] for x in ids]}, padding=True,
                                   return_tensors='pt').to(self.dev)
            h = self.m(**enc).last_hidden_state
            if self.pooling == 'cls':
                v = h[:, 0]
            elif self.pooling == 'last':  # left padding: the last position is the final token
                v = h[:, -1]
            else:  # mean pooling
                msk = enc['attention_mask'].unsqueeze(-1).to(h.dtype)
                v = (h * msk).sum(1) / msk.sum(1)
            v = torch.nn.functional.normalize(v.float(), dim=-1)
            out[idx] = v.cpu().numpy().astype(np.float16)
            i += bs
        return out


class Cross:
    def __init__(self, name='BAAI/bge-reranker-v2-m3', device='cuda', max_len=512):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.dev, self.max_len = device, max_len

    @torch.inference_mode()
    def score(self, pairs, batch_tokens=16384):
        """pairs: list of (query, passage); returns raw logits (float32)."""
        lens = [len(q) + len(p) for q, p in pairs]
        order = np.argsort(lens)[::-1]
        out = np.zeros(len(pairs), dtype=np.float32)
        i = 0
        while i < len(order):
            est = min(self.max_len, lens[order[i]] // 3 + 8)
            bs = max(1, batch_tokens // est)
            idx = order[i:i + bs]
            enc = self.tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation='only_second',
                           max_length=self.max_len, return_tensors='pt').to(self.dev)
            out[idx] = self.m(**enc).logits.view(-1).float().cpu().numpy()
            i += bs
        return out
