"""Make vLLM's Triton unified attention fit Turing (sm75, 64 KB shared memory) for head size 512.

Gemma-4 full-attention layers use head_dim 512; the default launch (KV tile 32, Triton's default
num_stages) needs 96 KB of shared memory. On GPUs below sm80 we use a KV tile of 16 and one stage.
CUDA graphs and torch.compile stay enabled. The patch is idempotent.
Usage: python -I tools/patch_vllm_t4.py
"""
import importlib.util
import pathlib

spec = importlib.util.find_spec('vllm')
F = pathlib.Path(spec.origin).parent / 'v1/attention/ops/triton_unified_attention.py'
src = F.read_text()
MARK = '# [icer-t4-patch]'
ANCHOR = '    grid: tuple[Any, ...]\n    if not use_3d:\n'
PATCH = (f'    {MARK}\n'
         '    if head_size_padded >= 512 and torch.cuda.get_device_capability(q.device)[0] < 8:\n'
         '        TILE_SIZE_PREFILL = 16\n'
         '        TILE_SIZE_DECODE = 16\n'
         '        launch_num_stages = 1\n')
if MARK in src:
    print('already patched', F)
else:
    assert src.count(ANCHOR) == 1, 'anchor not found; vLLM version changed'
    F.write_text(src.replace(ANCHOR, PATCH + ANCHOR))
    print('patched', F)
