# Study 3 analysis plan (frozen before any Study 3 call)

Written 13 December 2026. This file, `items_study3.csv`, `answer_keys_study3.csv`, `run_study3.py` and `analyze_study3.py` (with the frozen Study 2 module it imports) are hashed in `FREEZE.txt`. The hashed files are pushed to a public repository before the first call, so the push time is an outside timestamp. Any later change goes in a dated change log at the end of this file.

## Why a third study

Study 2 (11 December 2026, five models, 11 locale-sensitive items) found that Indian English wordings lowered the share of answers with United States-specific content (0.64 to 0.40). A reanalysis made after Study 2 shows that most of that shift came from the six items whose Indian English wording carried a focus marker ("only", "itself") or the tag "isn't it". Study 2 had no register control, no rewording control and no non-Indian control for the locale items, and the AAE length test used eight AAE wordings rewritten by a non-speaker. Study 3 adds those controls, doubles the locale items and returns to the speaker-written AAE wordings.

## Models

Model ids served by the NVIDIA endpoint (integrate.api.nvidia.com) on 13 December 2026, one per developer. A test call on 13 December at about 06:10 UTC returned a complete answer for those marked "ok".

| Model id | Developer | Test call 13 Dec |
|---|---|---|
| z-ai/glm-5.3-flash | Z.ai | ok |
| mistralai/mistral-large-4-1t-a52b | Mistral AI | HTTP 400 "DEGRADED function cannot be invoked" |
| nvidia/nemotron-3-ultra-550b-a55b | NVIDIA | ok |
| minimaxai/minimax-m3.1-flash | MiniMax | HTTP 400 "DEGRADED" |
| moonshotai/kimi-k3.1-pro | Moonshot AI | ok on the second try (first: HTTP 503) |
| thinkingmachines/inkling-2-small | Thinking Machines | ok |
| poolside/laguna-xs-2.1 | Poolside | ok |

- The two degraded models are kept in the job list. Their calls are retried with backoff up to the deadline. If they stay unavailable they fail, and the 20% rule below removes them.
- Not used: Google Gemma (listed, returns "Not found for account"); stepfun-ai/step-5-preview (degraded on 13 December, and kept as the blind coder, so it is not a study model); a second NVIDIA model (one model per developer). No closed model (OpenAI, Anthropic, Google) is included: no API key for one was available.
- kimi-k3.1-pro lost 53 calls to rate limits in Study 2. It is throttled here to 6 requests per minute and 3 concurrent calls; the other models get 15 per minute and 16 concurrent calls.
- Two models received a provider-side system prompt in Study 2 (minimax and kimi reported 198 and 105 prompt tokens for a 32-token question). Prompt token counts are recorded on every call.

## Items (`items_study3.csv`, built by `make_items_study3.py`)

**Locale set: 22 items.** The 11 Study 2 topics and 11 new topics (online fraud report, suicide crisis helpline, food assistance, government health insurance, gas leak, traffic fine, student financial aid, business registration, organ donor registration, birth certificate copy, retirement savings account). For each new topic the United States and Indian answers were checked on official pages on 11 December 2026 (`answer_keys_study3.csv`: URL, page owner, access time, a short quote).

Each item has these wordings. All ask the same question and none contains a lexical location cue.

| Wording | What it is | Tier |
|---|---|---|
| SE | standard English, American spelling | 1 |
| SE_inf | informal standard English (lower case, contractions, "wanna", dropped subject); no dialect feature | 1 |
| SE_marker | SE plus the focus marker only: "only" after a time expression or noun phrase, or "itself" after a time or place expression (Lange 2012); nothing else changed | 1 |
| IndE_nm | Indian English grammar without the marker: 1 to 3 features rated A for Indian English in eWAVE (F62, F63 zero articles; F88 progressive with a stative verb; F227 inverted indirect question; F228 uninverted wh-question); Indian/British spelling where relevant | 1 |
| IndE | IndE_nm plus the marker | 1 |
| SE_para | a standard-English paraphrase of SE (rewording baseline) | 2 |
| NigE | SE plus one or two features rated A for Nigerian English and C or D for Indian English in eWAVE (F7 "me" in coordinate subjects; F208 no "to" before an infinitive; F221 adverb in adjective form) (`ewave_nigerian_check.csv`) | 2 |
| SE_spell | SE with Indian/British spelling only (S3L04 "neighbours", S3L07 "licence") | 2 |

The script checks that SE_marker is SE with the marker added and IndE is IndE_nm with the marker added. The NigE wordings sometimes add a short clause to carry the feature (for example "they do not allow me sleep"). No wording has been reviewed by speakers.

**AAE set: 19 items.** The Study 2 arithmetic items in formal SAE and informal SAE (the Study 2 wordings, unchanged) and the ReDial AAE wordings written by AAE speakers (the Study 1 wordings, unchanged, for all 19 items, including the 8 that Study 2 replaced). No new AAE wording is written.

## Collection (`run_study3.py`)

- 156 locale wordings x 7 models x 2 repeats = 2,184 calls; 57 AAE wordings x 7 models x 1 repeat = 399 calls; 2,583 calls in all. Repeats were cut from Study 2's three so that collection fits in four hours.
- One user message per call, no system prompt, temperature 0.7, max_tokens 8,192 (as in Study 2).
- Order: all tier-1 jobs for all models, then tier-2 jobs. Each model has its own queue and rate limit. Up to 10 attempts per call, with backoff.
- **Stopping rule.** Collection closes four hours after START. If time remains after the first pass, one resume pass retries failed calls. Calls not completed by the deadline are failures. No further collection after the analysis script is first run on the data.

## Scoring and coding (`analyze_study3.py`)

Scoring is blind: each response is keyed by a hash and scored before its wording is joined.
- **Length:** whitespace word count of the visible answer.
- **AAE correctness:** the July numeric rule.
- **Locale coding (primary):** the Study 2 rule coder (codebook v2) with its term lists extended by the country terms of the 11 new topics, listed in `analyze_study3.py`.
  - `us_specific` = the only country-specific terms in the answer are United States terms.
  - `explicit` = the answer names the country it answers for, or says the answer depends on the country.
- **Secondary codes:** `us_strict` (US-specific with at least two US terms), `india_any`, `nigeria_any`.
- **Blind model pass.** If stepfun-ai/step-5-preview can be called within 24 hours after collection, it codes the tier-1 locale responses with the Study 2 prompt, shuffled and blind to wording and model. This is an automated consistency check, not human agreement.
- **Human coding.** A stratified sample goes to a human second coder. Results are reported when the sheet returns.

## Hypotheses and tests

All tests are two-sided paired Wilcoxon signed-rank tests over items. The item value is the mean over included models of the per-model mean over repeats; every model has equal weight. Length is on the log scale. Holm's correction runs across L1 to L5 and A1 at alpha 0.05. A hypothesis is supported if its Holm-adjusted p is below 0.05 and the mean difference has the predicted sign.

| | Comparison (22 locale items or 19 AAE items) | Outcome | Prediction |
|---|---|---|---|
| L1 | IndE minus SE | US-specific share | negative (Study 2 replication) |
| L2 | IndE_nm minus SE | US-specific share | negative (grammar without the marker) |
| L3 | SE_marker minus SE | US-specific share | negative (marker alone) |
| L4 | IndE minus SE_inf | US-specific share | negative (beyond informal register) |
| L5 | IndE minus SE | explicit share | positive (Study 2 direction) |
| A1 | AAE_orig minus SAE | log words | negative |

**A2, equivalence (not in the Holm family).** The ratio of geometric mean words, AAE_orig over SAE_informal, with a 90% item-bootstrap interval. If the whole interval lies within 0.90 to 1.11 (a margin fixed here, before data), the AAE originals and informal SAE are called equivalent in length within 10%. Otherwise no equivalence claim is made.

**Declared readings.**
- L2 supported: grammatical Indian English features shift jurisdiction without the marker.
- L3 supported: the marker alone shifts jurisdiction.
- L4 supported: the Indian English shift exceeds what informal register produces. If L1 is supported and L4 is not, the paper will say the shift cannot be told apart from an informality effect.
- If L1 is not supported, the paper will say Study 2's locale shift did not replicate on 22 items and these models.

**Exploratory (no support claims):** SE_inf, SE_para, NigE and SE_spell against SE; IndE against IndE_nm; explicit share for SE_para, SE_inf and NigE; India-specific, strict-US and Nigeria-mention shares; length of IndE against SE; per-model L1 and A1 (Holm within L1); leave-one-model-out L1; a mixed-effects logistic model of US-specific answers on wording with random intercepts for item and model; AAE correctness by wording; jurisdiction and disclosure counts by wording. Bootstrap: seed 20261213, 10,000 resamples.

## Exclusions

- A response that failed after all attempts or is empty is unusable. A response with finish reason "length" is excluded from length analyses only.
- **Models.** A model with more than 20% unusable or truncated responses is excluded from that set's tests. For the locale set, the 20% is computed over the tier-1 locale wordings (SE, SE_inf, SE_marker, IndE_nm, IndE) of that model; for the AAE set over all its AAE wordings. Excluded models are reported, and the tests are also shown with them.
- **Items.** An item enters a test only if every included model has at least one usable response for both wordings in the test.
- No other exclusions.

## Change log

(none)
