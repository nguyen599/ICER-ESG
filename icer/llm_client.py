"""Minimal OpenAI-compatible client for a local vLLM server, with JSON-schema output and token logging."""
import itertools
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class LLM:
    def __init__(self, url='http://localhost:8000', model='qwen35', timeout=600):
        self.urls = [u.rstrip('/') for u in url.split(',')]  # several replicas: round robin
        self.model, self.timeout, self._ctr = model, timeout, itertools.count()

    def chat(self, prompt, temperature=0.0, max_tokens=1024, schema=None, seed=0, system=None):
        msgs = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}]
        body = dict(model=self.model, messages=msgs, temperature=temperature,
                    max_tokens=max_tokens, seed=seed, chat_template_kwargs={'enable_thinking': False})
        if schema is not None:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'out', 'schema': schema}}
        url = self.urls[next(self._ctr) % len(self.urls)]
        req = urllib.request.Request(f'{url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        for attempt in range(5):
            try:
                r = json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
                break
            except Exception as e:  # noqa: BLE001 - retry transient server errors
                if attempt == 4:
                    return dict(text='', error=str(e)[:200], prompt_tokens=0, completion_tokens=0, latency=time.time() - t0)
                time.sleep(5 * (attempt + 1))
        u = r.get('usage', {})
        return dict(text=r['choices'][0]['message']['content'] or '', prompt_tokens=u.get('prompt_tokens', 0),
                    completion_tokens=u.get('completion_tokens', 0), latency=time.time() - t0)

    def map(self, prompts, workers=48, **kw):
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda p: self.chat(p, **kw), prompts))


def parse_json(text):
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        i, j = text.find('['), text.find('{')  # outermost value: whichever bracket opens first (e.g. in a ```json fence)
        s = text[i:text.rfind(']') + 1] if i >= 0 and (j < 0 or i < j) else text[j:text.rfind('}') + 1]
        try:
            return json.loads(s)
        except (json.JSONDecodeError, TypeError):
            return None
