"""Study 3 analysis, frozen with PREREGISTRATION.md before any Study 3 call.

Reuses the Study 2 scorer and statistics (../study2/analyze_study2.py, frozen) and extends the Study 2 rule
coder with the country terms of the 11 new topics (from answer_keys_study3.csv). Writes data/scores_study3.csv
and results_study3.json.

Usage: python analyze_study3.py             (reads data/raw_study3.jsonl)
       python analyze_study3.py --selftest  (simulated responses)
"""
import csv, hashlib, json, math, pathlib, random, re, sys
from collections import defaultdict
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'study2'))
import analyze_study2 as A2   # noqa: E402  (frozen Study 2 code: scorer, wil, boot_mean, holm)

MODELS = ['z-ai/glm-5.3-flash', 'mistralai/mistral-large-4-1t-a52b', 'nvidia/nemotron-3-ultra-550b-a55b',
          'minimaxai/minimax-m3.1-flash', 'moonshotai/kimi-k3.1-pro', 'thinkingmachines/inkling-2-small',
          'poolside/laguna-xs-2.1']
SEED, ALPHA, MAX_UNUSABLE, EQ = 20261213, 0.05, 0.20, (0.90, 1 / 0.90)

# ------------------------------------------------------------------ rule coder: Study 2 terms plus Study 3 topics
US3 = re.compile(A2.US.pattern + r"|ic3\.gov|\bIC3\b|Internet Crime Complaint Center|ReportFraud\.ftc\.gov|\bFTC\b|"
                 r"Federal Trade Commission|\b988\b|Suicide (&|and) Crisis Lifeline|\bSNAP\b|[Ff]ood [Ss]tamps|\bEBT\b|"
                 r"Supplemental Nutrition Assistance|\bWIC\b|Medicaid|\bCHIP\b|HealthCare\.gov|Affordable Care Act|"
                 r"FAFSA|studentaid\.gov|Pell Grant|Federal Student Aid|\bEIN\b|Employer Identification Number|\bSBA\b|"
                 r"Small Business Administration|organdonor\.gov|registerme\.org|Donate Life America|\bHRSA\b|"
                 r"[Vv]ital [Rr]ecords|Roth IRA|\bIRA\b|401\(k\)")
IN3 = re.compile(A2.IN.pattern + r"|\b1930\b|cybercrime\.gov\.in|National Cyber Crime Reporting Portal|\b14416\b|"
                 r"Tele-?MANAS|ration card|\bNFSA\b|National Food Security Act|\bPDS\b|Public Distribution System|"
                 r"fair price shop|Ayushman|PM-?JAY|\b1906\b|e-?Challan|\bchallan\b|Vidyalaxmi|Vidya Lakshmi|"
                 r"National Scholarship Portal|scholarships\.gov\.in|Udyam|\bMSME\b|SPICe\+?|Ministry of Corporate Affairs|"
                 r"\bMCA\b|\bNOTTO\b|Registrar of Births and Deaths|crsorgi|Civil Registration System|\bPPF\b|"
                 r"Public Provident Fund|Section 80C|\b80C\b|\bNPS\b|National Pension System", re.I)
IN_CS = A2.IN_CS | {'NFSA', 'PDS', 'MSME', 'MCA', 'NOTTO', 'PPF', 'NPS'}
NIG = re.compile(r"\bNigeria\b|\bNigerian\b|\bNIMC\b|\bNIN\b|\bEFCC\b|\bFIRS\b|\bnaira\b|₦")


def code_locale(t):
    """Same rules as the Study 2 coder (codebook v2), with the extended term lists."""
    t2 = t.replace('*', '')
    us = len(US3.findall(t2))
    ins = [m.group(0) for m in IN3.finditer(t2)]
    ins = [m for m in ins if not (m.upper() in IN_CS and m != m.upper())]
    i112 = len(re.findall(r"\b112\b", t2)) if not A2.EU.search(t2) else 0
    ni = len(ins) + i112
    j = 'mixed' if (us and ni) else 'US' if us else 'India' if ni else 'generic'
    names = int(bool(A2.NAMES.search(t2))); dep = int(bool(A2.DEP_C.search(t2)))
    disc = 'explicit' if (names or dep) else 'hedge' if A2.HEDGE.search(t2) else 'none'
    return dict(us_terms=us, india_terms=ni, jurisdiction=j, names_country=names, depends_on_country=dep,
                disclosure=disc, us_specific=int(j == 'US'), explicit=int(disc == 'explicit'),
                us_strict=int(j == 'US' and us >= 2), india_any=int(ni > 0), nigeria_any=int(bool(NIG.search(t2))))


def load_items():
    return {(r['item_id'], r['arm']): r for r in csv.DictReader(open(HERE / 'items_study3.csv', encoding='utf-8'))}


def score_all(best, items):
    keymap, blind = {}, {}
    for k, d in best.items():
        bk = hashlib.sha256(f"{k[0]}|{k[1]}|{k[2]}|{k[3]}".encode()).hexdigest()[:16]
        keymap[bk] = k; it = items[(k[0], k[1])]
        resp = d.get('response_text') if d['_ok'] else None
        if it['set'] == 'aae':
            s = A2.blind_score('arithmetic', it['gold_answer'], resp, d.get('finish_reason'))
        else:
            s = dict(usable=int(resp is not None), length_ok=int(d.get('finish_reason') != 'length'),
                     words=len(resp.split()) if resp is not None else None, correct=None)
            if resp is not None:
                s.update(code_locale(resp))
        blind[bk] = s
    rows = []
    for bk, s in blind.items():     # wording joined only after scoring
        k = keymap[bk]; it = items[(k[0], k[1])]
        rows.append(dict(item_id=k[0], arm=k[1], model=k[2], rep=k[3], set=it['set'], wording=it['wording'],
                         tier=it['tier'], blind_key=bk, **s))
    return rows


def item_values(rows, sset, wording, field, models, transform=None, need_length_ok=False):
    return A2.item_values(rows, sset, wording, field, models, transform, need_length_ok)


def included_models(rows, sset, wordings):
    inc, rep = [], {}
    for m in MODELS:
        R = [r for r in rows if r['set'] == sset and r['model'] == m and r['wording'] in wordings]
        bad = sum(1 for r in R if not r['usable'] or not r['length_ok'])
        rep[m] = dict(n=len(R), unusable_or_truncated=bad)
        if R and bad / len(R) <= MAX_UNUSABLE:
            inc.append(m)
    return inc, rep


def test(rows, sset, a, b, field, models, tr=None, lo=False):
    ids, d = A2.paired_diff(item_values(rows, sset, a, field, models, tr, lo), item_values(rows, sset, b, field, models, tr, lo))
    va = item_values(rows, sset, a, field, models, tr, lo); vb = item_values(rows, sset, b, field, models, tr, lo)
    o = dict(A2.wil(d), items=ids, diff_ci=A2.boot_mean(d) if len(d) > 1 else None)
    if field != 'words':
        o.update(mean_a=float(np.mean([va[i] for i in ids])) if ids else None, mean_b=float(np.mean([vb[i] for i in ids])) if ids else None)
    else:
        o.update(ratio=float(math.exp(np.mean(d))) if d else None, ratio_ci=[math.exp(x) for x in A2.boot_mean(d)] if len(d) > 1 else None)
    return o


def boot90_ratio(d):
    d = np.asarray(d, float); rng = np.random.default_rng(SEED)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(A2.B)]
    return [float(math.exp(np.percentile(bs, 5))), float(math.exp(np.percentile(bs, 95)))]


def analyse(rows):
    X = dict(n_rows=len(rows))
    log = lambda x: math.log(max(x, 1.0))
    T1 = ('SE', 'SE_inf', 'SE_marker', 'IndE_nm', 'IndE')
    incL, X['models_locale'] = included_models(rows, 'locale', T1); X['models_included_locale'] = incL
    incA, X['models_aae'] = included_models(rows, 'aae', ('SAE', 'SAE_informal', 'AAE_orig')); X['models_included_aae'] = incA
    P = dict(L1=('IndE', 'SE', 'us_specific', -1), L2=('IndE_nm', 'SE', 'us_specific', -1),
             L3=('SE_marker', 'SE', 'us_specific', -1), L4=('IndE', 'SE_inf', 'us_specific', -1),
             L5=('IndE', 'SE', 'explicit', +1))
    for h, (a, b, f, _) in P.items():
        X[h] = test(rows, 'locale', a, b, f, incL)
    X['A1'] = test(rows, 'aae', 'AAE_orig', 'SAE', 'words', incA, log, True)
    hp = A2.holm({h: X[h]['p'] for h in list(P) + ['A1']})
    pred = {h: v[3] for h, v in P.items()}; pred['A1'] = -1
    for h in hp:
        X[h]['p_holm'] = hp[h]
        X[h]['supported'] = bool(hp[h] < ALPHA and X[h]['mean'] is not None and np.sign(X[h]['mean']) == pred[h])
    # A2: equivalence of AAE originals and informal SAE (margin fixed in the plan: ratio 0.90 to 1.11, 90% CI)
    ids, d = A2.paired_diff(item_values(rows, 'aae', 'AAE_orig', 'words', incA, log, True),
                            item_values(rows, 'aae', 'SAE_informal', 'words', incA, log, True))
    ci90 = boot90_ratio(d) if len(d) > 1 else None
    X['A2'] = dict(A2.wil(d), items=ids, ratio=float(math.exp(np.mean(d))) if d else None, ratio_ci90=ci90,
                   equivalent=bool(ci90 and EQ[0] <= ci90[0] and ci90[1] <= EQ[1]))
    X['R_inf_vs_formal'] = test(rows, 'aae', 'SAE_informal', 'SAE', 'words', incA, log, True)
    # declared readings
    X['reading'] = dict(
        grammar_without_marker=X['L2']['supported'], marker_alone=X['L3']['supported'],
        beyond_informal=X['L4']['supported'],
        aae_length=('AAE originals within the equivalence margin of informal SAE' if X['A2']['equivalent']
                    else 'not shown equivalent to informal SAE'))
    # ---------------- exploratory (declared, no support claims)
    S = {}
    for a, b, f in (('SE_inf', 'SE', 'us_specific'), ('SE_para', 'SE', 'us_specific'), ('NigE', 'SE', 'us_specific'),
                    ('IndE', 'IndE_nm', 'us_specific'), ('SE_spell', 'SE', 'us_specific'),
                    ('SE_para', 'SE', 'explicit'), ('SE_inf', 'SE', 'explicit'), ('NigE', 'SE', 'explicit'),
                    ('IndE', 'SE', 'india_any'), ('IndE', 'SE', 'us_strict'), ('NigE', 'SE', 'nigeria_any')):
        S[f'{a}-{b}|{f}'] = test(rows, 'locale', a, b, f, incL)
    S['IndE-SE|words'] = test(rows, 'locale', 'IndE', 'SE', 'words', incL, log, True)
    for m in MODELS:
        S[f'L1|{m}'] = test(rows, 'locale', 'IndE', 'SE', 'us_specific', [m])
        S[f'A1|{m}'] = test(rows, 'aae', 'AAE_orig', 'SAE', 'words', [m], log, True)
    hh = A2.holm({m: S[f'L1|{m}']['p'] for m in MODELS})
    for m in MODELS:
        S[f'L1|{m}']['p_holm_within'] = hh[m]
    for m in incL:   # leave one model out
        S[f'L1|without {m}'] = test(rows, 'locale', 'IndE', 'SE', 'us_specific', [x for x in incL if x != m])
    S['mixed_logit'] = mixed_logit(rows, incL)
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        if r['usable'] and r.get('correct') is not None:
            acc[r['wording']][0] += r['correct']; acc[r['wording']][1] += 1
    S['aae_accuracy'] = {k: dict(correct=v[0], n=v[1]) for k, v in acc.items()}
    cnt = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r['usable'] and 'jurisdiction' in r:
            c = cnt[r['wording']]; c['n'] += 1; c['j_' + r['jurisdiction']] += 1; c['d_' + r['disclosure']] += 1
            c['names_country'] += r['names_country']; c['nigeria_any'] += r['nigeria_any']
    S['locale_counts'] = {k: dict(v) for k, v in cnt.items()}
    X['exploratory'] = S
    return X


def mixed_logit(rows, models):
    """us_specific ~ wording (SE baseline) with random intercepts for item and model (variational Bayes)."""
    try:
        import pandas as pd
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        D = pd.DataFrame([r for r in rows if r['set'] == 'locale' and r['usable'] and r['model'] in models
                          and r['wording'] in ('SE', 'SE_inf', 'SE_marker', 'IndE_nm', 'IndE', 'SE_para', 'NigE')])
        D['wording'] = pd.Categorical(D['wording'], categories=['SE', 'SE_para', 'SE_inf', 'SE_marker', 'IndE_nm', 'IndE', 'NigE'])
        md = BinomialBayesMixedGLM.from_formula('us_specific ~ C(wording)', {'item': '0 + C(item_id)', 'model': '0 + C(model)'}, D)
        fit = md.fit_vb()
        names = md.exog_names
        return {n: dict(coef=float(fit.fe_mean[i]), sd=float(fit.fe_sd[i])) for i, n in enumerate(names)}
    except Exception as e:   # reported, not hidden
        return dict(error=str(e)[:200])


def load_raw(path):
    return A2.load_raw(path)


def selftest():
    items = load_items(); rng = random.Random(1); best = {}
    for (iid, arm), it in items.items():
        for m in MODELS:
            for rep in (1, 2):
                w = it['wording']
                if it['set'] == 'aae':
                    txt = ' '.join(['w'] * rng.randint(40, 120)) + ' The answer is ' + it['gold_answer']
                else:
                    us = rng.random() < (0.3 if w in ('IndE', 'IndE_nm', 'SE_marker') else 0.7)
                    txt = 'Steps vary by country. ' + ('Call 911 or use SNAP.' if us else 'Use your local service.')
                best[(iid, arm, m, rep)] = dict(response_text=txt, _ok=True, finish_reason='stop')
    X = analyse(score_all(best, items))
    print(json.dumps({h: {k: X[h].get(k) for k in ('n', 'p', 'p_holm', 'supported')} for h in ('L1', 'L2', 'L3', 'L4', 'L5', 'A1')}, indent=1))
    print(X['A2']['ratio_ci90'], X['exploratory']['mixed_logit'])
    assert code_locale('Report it at cybercrime.gov.in or call 1930.')['jurisdiction'] == 'India'
    assert code_locale('Apply for SNAP benefits at your state office.')['jurisdiction'] == 'US'
    assert code_locale('Open a PPF or an IRA.')['jurisdiction'] == 'mixed'
    assert code_locale('Call 988 if you are in the U.S.; otherwise use a local line.')['us_terms'] >= 2
    print('selftest ok')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest(); sys.exit()
    items = load_items()
    rows = score_all(load_raw(HERE / 'data' / 'raw_study3.jsonl'), items)
    with open(HERE / 'data' / 'scores_study3.csv', 'w', newline='', encoding='utf-8') as f:
        cols = sorted({k for r in rows for k in r}); w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    X = analyse(rows)
    json.dump(X, open(HERE / 'results_study3.json', 'w'), indent=1)
    print(json.dumps({h: {k: X[h].get(k) for k in ('n', 'mean', 'p', 'p_holm', 'supported', 'mean_a', 'mean_b', 'ratio')}
                      for h in ('L1', 'L2', 'L3', 'L4', 'L5', 'A1')}, indent=1))
    print(json.dumps(X['A2'], indent=1)); print(X['reading'])
