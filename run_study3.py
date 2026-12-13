"""Study 3 collection (frozen with PREREGISTRATION.md before any call).

One user message per call, no system prompt, temperature 0.7, max_tokens 8192. Every call's final record is
appended to data/raw_study3.jsonl with a UTC timestamp. The API key is read from NVIDIA_API_KEY and never written.

Order: tier 1 (confirmatory) jobs for all models first, interleaved, then tier 2 (exploratory) jobs.
Each model has its own rate gate and concurrency limit, so a slow or failing model does not hold up the others.
Collection closes four hours after START (DEADLINE_S). One resume pass for failed calls runs only if time
remains before the deadline. Calls not completed by the deadline are recorded as failures ("deadline").
"""
import csv, datetime, json, os, pathlib, random, threading, time, urllib.error, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / 'data'; DATA.mkdir(exist_ok=True)
KEY = os.environ.get('NVIDIA_API_KEY', '').strip()
if not KEY:
    raise SystemExit('NVIDIA_API_KEY is not set.')
URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
MODELS = ['z-ai/glm-5.3-flash', 'mistralai/mistral-large-4-1t-a52b', 'nvidia/nemotron-3-ultra-550b-a55b',
          'minimaxai/minimax-m3.1-flash', 'moonshotai/kimi-k3.1-pro', 'thinkingmachines/inkling-2-small',
          'poolside/laguna-xs-2.1']
RPM = {m: 15 for m in MODELS}; RPM['moonshotai/kimi-k3.1-pro'] = 6
CONC = {m: 16 for m in MODELS}; CONC['moonshotai/kimi-k3.1-pro'] = 3
REPS = {'locale': 2, 'aae': 1}
TEMP, MAX_TOKENS, MAX_ATTEMPTS = 0.7, 8192, 10
DEADLINE_S = 4 * 3600
OUT = DATA / 'raw_study3.jsonl'; EVT = DATA / 'events_study3.log'
T0 = time.time()
lock = threading.Lock()
gates = {m: [threading.Lock(), 0.0] for m in MODELS}
sems = {m: threading.Semaphore(CONC[m]) for m in MODELS}
stats = dict(done=0, fail=0, r429=0, r5xx=0, r400=0)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def evt(msg):
    with lock:
        with open(EVT, 'a', encoding='utf-8') as f:
            f.write(f'{now()} {msg}\n')


def left():
    return DEADLINE_S - (time.time() - T0)


def gate(m):
    g = gates[m]
    with g[0]:
        wait = g[1] + 60.0 / RPM[m] - time.time()
        if wait > 0:
            time.sleep(wait)
        g[1] = time.time()


def write(rec):
    with lock:
        with open(OUT, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        stats['done'] += 1; stats['fail'] += bool(rec.get('error')); n = stats['done']
    if n % 100 == 0:
        evt(f"PROGRESS {n} failed={stats['fail']} r429={stats['r429']} r5xx={stats['r5xx']} r400={stats['r400']}")


def run(row, m, rep, passname):
    body = json.dumps({'model': m, 'messages': [{'role': 'user', 'content': row['prompt']}],
                       'temperature': TEMP, 'max_tokens': MAX_TOKENS}).encode()
    rec, err, a = None, None, 0
    base = dict(item_id=row['item_id'], arm=row['arm'], model=m, rep=rep, set=row['set'], tier=int(row['tier']),
                prompt_sent=row['prompt'], temperature=TEMP, max_tokens=MAX_TOKENS, pass_name=passname)
    while a < MAX_ATTEMPTS and left() > 0:
        a += 1
        if True:
            gate(m)
            try:
                req = urllib.request.Request(URL, data=body, headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
                d = json.load(urllib.request.urlopen(req, timeout=900))
                ch = d['choices'][0]; msg = ch.get('message', {})
                rec = dict(base, response_text=msg.get('content'), reasoning_content=msg.get('reasoning_content') or msg.get('reasoning'),
                           timestamp_utc=now(), finish_reason=ch.get('finish_reason'), usage=d.get('usage'),
                           model_returned=d.get('model'), attempt_count=a, error=None)
                break
            except urllib.error.HTTPError as e:
                err = f'HTTP {e.code}'
                with lock:
                    if e.code == 429: stats['r429'] += 1
                    elif e.code >= 500: stats['r5xx'] += 1
                    elif e.code == 400: stats['r400'] += 1
                retry = e.code in (400, 404, 408, 409, 425, 429) or e.code >= 500   # 400 here is "DEGRADED function"
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:150]}'; retry = True
        if not retry:
            break
        time.sleep(min(600, 30 * 2 ** (a - 1)) + random.uniform(0, 5))
    if rec is None:
        rec = dict(base, response_text=None, reasoning_content=None, timestamp_utc=now(), finish_reason=None, usage=None,
                   model_returned=None, attempt_count=a, error=err or 'deadline')
    write(rec)


def launch(jobs, passname):
    """Each model has its own queue served by CONC[m] worker threads, in job order."""
    import queue
    qs = {m: queue.Queue() for m in MODELS}
    for row, m, rep in jobs:
        qs[m].put((row, rep))

    def worker(m):
        while left() > 0:
            try:
                row, rep = qs[m].get_nowait()
            except queue.Empty:
                return
            run(row, m, rep, passname)
        while True:   # deadline passed: record what is left as failures
            try:
                row, rep = qs[m].get_nowait()
            except queue.Empty:
                return
            run(row, m, rep, passname)

    ths = [threading.Thread(target=worker, args=(m,), daemon=True) for m in MODELS for _ in range(CONC[m])]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


items = list(csv.DictReader(open(HERE / 'items_study3.csv', encoding='utf-8')))
jobs = []
for tier in ('1', '2'):
    for rep in (1, 2):
        rows = [r for r in items if r['tier'] == tier and rep <= REPS[r['set']]]
        random.Random(20261213 + rep + int(tier)).shuffle(rows)
        jobs += [(r, m, rep) for r in rows for m in MODELS]
evt(f'START jobs={len(jobs)} models={MODELS} temp={TEMP} max_tokens={MAX_TOKENS} rpm={RPM} deadline_h=4')
launch(jobs, 'main')
evt(f"MAIN_DONE written={stats['done']} failed={stats['fail']}")
if left() > 0:
    ok = set()
    for line in open(OUT, encoding='utf-8'):
        r = json.loads(line)
        if not r.get('error'):
            ok.add((r['item_id'], r['arm'], r['model'], r['rep']))
    redo = [(r, m, rep) for r, m, rep in jobs if (r['item_id'], r['arm'], m, rep) not in ok]
    evt(f'RESUME jobs={len(redo)}')
    launch(redo, 'resume')
evt(f"FINISHED written={stats['done']} failed={stats['fail']} elapsed_min={(time.time() - T0) / 60:.1f}")
print(json.dumps(stats))
