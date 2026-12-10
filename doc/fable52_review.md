# Claude Fable 5.2 Hiring-Manager Review (`finetune-qlora-vs-frontier`)

> Reviewer persona: Staff ML Systems / Applied AI Hiring Manager (Databricks / Meta / Stripe)
> Model: `claude-fable-5-2[1m]` via Claude CLI (`--no-session-persistence`)

---

## Pass 1 — Baseline Audit (Pre-Upgrade)

### 1. Verdict & Score (Pre-Upgrade)

**No Hire at Staff on pre-upgrade state; Lean Hire at Senior once P0s below are fixed.**

| Dimension | Score | Why |
|---|---:|---|
| Technical rigor | **5.5 / 10** | Real GPU runs, real API costs, and an honestly reported OOD collapse — but the headline ablation was confounded six ways, cost math assumed a saturated GPU without fixed-instance break-even, and hybrid numbers were true by construction without flagging unlabeled drift. |
| UI/UX | **3.0 / 10 as shipped** (~6 once runnable) | `ui/app.js` had a JS `SyntaxError` on unquoted dotted keys (`base_qwen25_1.5b:`) and dotted member access (`data.models.qlora_qwen25_1.5b`), `/api/architecture.svg` broke on static CloudFront/S3, and interactive decision tools (animated routing flow, payback/utilization slider, field-level diff) were missing. |

### 2. Critical Technical & Documentation Gaps Identified

1. **Stale Run-1 hyperparameters in `doc/system_design.md` and `ui/index.html`:**
   - `doc/system_design.md:11,25,27` listed `r=16, alpha=32`, LR `2e-4`, 3 epochs, effective batch `16`, `~18.5M` LoRA params, `~200` prompt tokens, and `24 GB` VRAM, contradicting `bench/results/results.json` (`r=32, alpha=64`, LR `3e-4`, 6 epochs, effective batch `8`, `36,929,536` trainable params, `274.0` avg prompt tokens, `22.3 GB` A10G VRAM).
   - `ui/index.html:16,82` hardcoded `r=16` / `r=16/alpha=32`.
2. **Run 1 -> Run 2 (+66 pp) was confounded across six variables:**
   - Changed loss masking (full-sequence -> completion-only), LoRA rank/alpha (`16/32` -> `32/64`), epochs (`3` -> `6`), optimizer steps (`114` -> `450`), LR (`2e-4` -> `3e-4`), and effective batch size (`16` -> `8`) simultaneously.
   - The `~78%` figure is prompt token share (`274 / (274 + 78.5) = 77.7%`), not a directly measured gradient norm share.
3. **"Final Loss" (`0.0570`) mislabeled and non-comparable across runs:**
   - `0.0570` is `train_result.training_loss` (mean over all 450 steps); the final logged step (step 450) loss is `0.0063`.
   - Run 1's `0.5857` averaged over prompt + completion tokens while Run 2 averaged over completion tokens only.
   - No separate validation split existed; `test.jsonl` was used to select Run 2 over Run 1.
4. **Cost comparison omitted fixed-instance utilization & operating-point separation:**
   - `$0.562/10k` is marginal cost at saturated `batch=16` (`388.1` completion tok/s ≈ `17,798` tickets/hr).
   - A dedicated `$1.00/hr` (`$720/month`) A10G only beats pay-per-token APIs above **~1,459 tickets/hr** (`8.2%` of `batch=16` capacity) vs. `Qwen2.5-72B` (`$6.854/10k`, ~`1.05M` tickets/month) or **~889 tickets/hr** (`5.0%` capacity) vs. `Llama-3.3-70B` (`$11.243/10k`, ~`640k` tickets/month).
   - At `batch=1` (`~1,797` tickets/hr ceiling), beating `Qwen2.5-72B` requires `81.2%` utilization.
   - Prompt caching on the `1,809`-token static API prefix was not modeled; Run 1's `$0.1301` experiment cost was excluded from the 328-ticket marginal payback.
5. **Mixed operating points & cherry-picked latency claims:**
   - Table rows paired `batch=1` latency (`1,993.8 / 2,135.5 ms`) with `batch=16` cost (`$0.562/10k`), while `batch=16` latency was not measured.
   - `Llama-3.3-70B` (`1,184.6 / 1,831.2 ms`) beat vanilla HF `generate()` QLoRA (`1,993.8 / 2,135.5 ms`) on both p50 and p95; QLoRA only beat `Qwen2.5-72B` (`3,825.0 / 5,810.4 ms`).
   - Bold on `$0.1594/1M` was misleading (Base 1.5B is `$0.0592/1M` because of 6.6x longer prompts), and unmeasured "4–5x vLLM speedup" should be removed.
6. **OOD framing & Hybrid Router limitations:**
   - The 20-ticket OOD split tests **explicit inline runtime instruction override** (5 addenda × 4 tickets), not unlabeled distribution drift.
   - `is_ood_ticket` matches `[RUNTIME POLICY ADDENDUM]` deterministically, making Hybrid's `100%` OOD score true by construction (relabeling `Qwen2.5-72B`'s OOD row). Unlabeled drift in production requires confidence/entropy routing, canary probes, or disagreement sampling.
   - Hybrid table row showed in-domain cost only (`$0.562/10k`); blended cost is `$0.562·(1-f) + $7.135·f` (`$1.657/10k` at the benchmark's `20/120 = 16.7%` OOD share).
7. **Guardrail & fault-injection honesty:**
   - `routed_frontier_fallback = 0` on the real 100 in-domain tickets: deterministic validators catch format/schema/PII faults, NOT semantic threshold errors on schema-valid JSON.
   - All 5 fault modes shared the same 10 in-domain tickets; "Recovery Rate 100%" meant **valid-JSON recovery** (8/10 exact match).
8. **Statistical rigor & missing error analysis:**
   - Added exact Wilson 95% CIs (`88%` -> `[80.2%, 93.0%]`, `83%` -> `[74.5%, 89.1%]`, `55%` -> `[34.2%, 74.2%]`) and paired exact McNemar tests (`ID QLoRA vs Qwen-72B: p = 1.00`, `ID QLoRA vs Llama-70B: p = 0.405`, `ID QLoRA vs Base: p = 1.97e-11`, `OOD QLoRA vs Frontier/Base: p = 0.0039`).
   - Needed explicit error analysis of the 12 QLoRA ID errors (5 `POL-BILLING-07`, 4 `POL-IAM-05`, 3 `POL-OUTAGE-04` — 100% numeric threshold/escalation, 0% queue/policy errors; only 3 shared misses with Qwen-72B) and the 9 QLoRA OOD errors (5 SLA-value snaps to `4h` + 4 full policy-prior overrides).
   - Needed explicit "Why an LLM, and Benchmark Limits" section (oracle `rules.py` over structured metadata vs. unstructured enterprise prose + PII redaction, synthetic templates, single seed, 600 examples vs. 3-shot prompt asymmetry, and calling 70B/72B "large prompted open-weight models").

### 3. Critical UI/UX & Static CloudFront Gaps Identified

1. **P0 JS `SyntaxError`:** Unquoted `base_qwen25_1.5b:` keys and `data.models.qlora_qwen25_1.5b` member access broke `ui/app.js` completely.
2. **P0 Broken static SVG:** `/api/architecture.svg` and `../doc/architecture.svg` fail on static AWS CloudFront S3 hosting.
3. **Static-first fetch order:** Fetching `/api/results` before `./data/results.json` triggers guaranteed 403/404 requests on CloudFront.
4. **20-second scannability:** Lacked an executive verdict banner, honest cost range (`$0.562` b=16 to `$5.563` b=1), Wilson intervals, and prominent OOD rigidity highlight.
5. **Missing interactive decision tools:** Needed animated routing & trade-off SVG flow (with OOD-share blended cost), interactive ticket-volume & GPU-utilization payback slider, improved Pareto chart (ticks, log-X, zoomed-Y, CI whiskers, non-overlapping QLoRA/Hybrid labels, tooltips, frontier line), log-scale training loss curve, and field-by-field highlighted diff inspector with full HTML escaping, keyboard accessibility, and `#ticket=` deep links.

### 4. Action Checklist (Executed in Pass 1 -> Pass 2)

#### Documentation Fixes
- [x] Sync `doc/system_design.md` and `ui/index.html` to exact `bench/results/results.json` values (`r=32, alpha=64`, LR `3e-4`, 6 epochs, effective batch `8`, `36,929,536` params, `274.0` avg prompt tokens, `22.3 GB` A10G VRAM).
- [x] Retitle Run 1 vs Run 2 comparison honestly as a **Before / After (Confounded Multi-Variable Upgrade)** listing all 6 changed variables, prompt token share (`77.7%`), and labeling `0.0570` as run-average training loss vs. `0.0063` final logged step loss (with non-comparability caveat).
- [x] Add explicit **Cost Model & GPU Utilization Assumptions** separating `batch=1` vs. `batch=16` operating points, fixed `$1.00/hr` (`$720/mo`) crossover thresholds (`1,459 tickets/hr` vs. Qwen-72B, `889 tickets/hr` vs. Llama-70B), combined Run 1 + Run 2 payback (`535` tickets), and unmodeled prompt-caching caveat.
- [x] Correct latency claims (state `Llama-3.3-70B` wins p50/p95 over unoptimized HF `generate()` QLoRA, while QLoRA delivers a 2.7x tighter tail than `Qwen2.5-72B`; drop unmeasured vLLM multiplier and misleading `$0.1594/1M` bold).
- [x] Add exact **Wilson 95% CIs**, **paired McNemar exact p-values**, **in-domain + OOD error analysis** (from `ui/data/diffs.json`), **blended hybrid cost formula**, **`routed_frontier_fallback = 0` caveat**, **valid-JSON recovery wording**, and **"Why an LLM, and Benchmark Limits"** section.

#### UI/UX & Static CloudFront Upgrades
- [x] Fix all JS syntax (`["qlora_qwen25_1.5b"]`), enforce `node --check ui/app.js` in CI.
- [x] Bundle `ui/architecture.svg` and load `./data/results.json`, `./data/diffs.json`, `./architecture.svg` via clean relative paths (zero `/api/` calls required on CloudFront; still works identically on FastAPI).
- [x] Add **20-Second Executive Verdict Banner + Animated KPI Count-Up Cards** with Wilson CIs, cost range, and clickable HF Hub Adapter / Dataset / GPU Job links.
- [x] Build **Bespoke Interactive Animated SVG Routing & Trade-Off Flow** with Play/Pause/Scenario Switcher (In-Domain Fast Path, OOD Escape Hatch, Run 1->2 Training Upgrade, Guardrail Fault Recovery) + OOD-share blended cost slider.
- [x] Build **Interactive Pareto Frontier Chart** (ticks, log-X, zoomed-Y, Wilson 95% CI whiskers, jittered/clear QLoRA vs Hybrid labels, tooltips, frontier polyline) + **Interactive Ticket Volume & GPU Utilization Payback Simulator** (100 to 1,000,000 tickets + hourly utilization mode with `1,459/hr` crossover + batch=1/batch=16 toggle).
- [x] Upgrade **Loss Curve** to log Y-axis with ticks and mean (`0.0570`) vs. step-450 (`0.0063`) callout.
- [x] Upgrade **Prediction Error Inspector** to field-by-field ground-truth comparison table with red/green mismatch highlighting, all-5-model filters, `#ticket=` deep links, keyboard navigation, and complete HTML escaping.
- [x] Add Light/Dark theme persistence (`prefers-color-scheme`), favicon, meta tags, and responsive polish.

---

## Pass 2 — Final Sign-Off Review (Post-Upgrade)

### 1. Final Verdict & Updated Scores (`claude-fable-5-2[1m]`)

| Dimension | Pass 1 Score | Pass 2 Score | Pass 2 Reviewer Note |
|---|---:|---:|---|
| **Technical Rigor** | 5.5 / 10 | **9.0 / 10** | Every recomputed Wilson CI, paired McNemar p-value, utilization crossover, payback calculation, and disaggregated error count reconciles cleanly against `results.json` and `diffs.json`. |
| **UI/UX** | 3.0 / 10 | **8.0 / 10** (+ P1s fixed below) | Clean static CloudFront-ready dashboard with animated flow, Pareto, Payback/GPU utilization simulator, log-scale loss, and field-level diff inspector. |
| **Hiring Decision** | No Hire (Staff) | **Hire (Staff-leaning) — Approved to ship once P1-1 & P1-2 are fixed** | *"The benchmark itself is defensible in a Staff loop as it stands."* |

### 2. Pass 2 Independent Math & Rigor Verification (Passed Cleanly)
- **Consistency:** `README.md`, `doc/system_design.md`, and `ui/` match `bench/results/results.json`; `ui/data/results.json` is byte-identical to `bench/results/results.json`; zero `/api/` paths in `ui/`.
- **Recomputed Statistics:** All 5 Wilson 95% CIs verified; McNemar exact p-values verified (`48/3 -> 1.97e-11`, `9/9 -> 1.00`, `14/9 -> 0.405`, `0/9 -> 0.0039`); economics verified (`1,459/hr`, `889/hr`, `17,798/hr`, `1,797/hr`, `8.2% / 5.0% / 81.2%`, paybacks `328 / 535 / 194 / 1,599 / 364`, blended `$1.657` / `$5.825`).
- **Error Analysis & Honesty:** Exact 12 QLoRA ID misses (5 billing, 4 IAM, 3 outage), 12 Qwen-72B misses (3 `POL-VIP-10`), 3 shared misses, and 9 OOD misses (`5` SLA snaps + `4` full overrides) verified; confounded 6-variable Run 1 -> Run 2 framing, separated operating points, Llama latency concession, prompt-caching caveat, `routed_frontier_fallback=0`, unlabeled-drift limit, and "Why an LLM" section all verified.

### 3. Pass 2 P1 Blockers & P2 Polishes — All Resolved Pre-Ship
- [x] **P1-1 (Stale `r=16, alpha=32` in architecture diagram):** Updated `doc/make_architecture.py` (`r=32, alpha=64` and `274-tok Compact Prompt`), regenerated `doc/architecture.excalidraw` and `doc/architecture.svg`, and synced `ui/architecture.svg`. Verified zero `r=16` matches across diagram files.
- [x] **P1-2 (Inspector keyboard navigation losing focus on keypress):** Updated `selectTicket()` in `ui/app.js` to toggle `.active` and `aria-selected` in-place rather than destroying `listEl.innerHTML`, preserving keyboard focus across continuous `ArrowDown` / `ArrowUp` / `Enter` / `Space` navigation.
- [x] **P2 Polishes applied:** Fixed Zoom-Y toggle label (`30–104%`), added dashed halo ring for single dominant Pareto optimal point, added keyboard `focus`/`blur` tooltip support on Pareto points, prevented `#ticket=` permalink clicks from resetting active filters when ticket is already visible, computed crossover & OOD-mix accuracy dynamically from `results.json`, refined verdict phrasing ("statistically indistinguishable at n=100" + `1,751` total tickets/hr at 16.7% OOD), and linked Run 1 HF Job [`6b18f4856c85904311536b09`](https://huggingface.co/jobs/ritwika96/6b18f4856c85904311536b09) in `README.md`.

**Final Ship Status:** Both Pass 2 P1 blockers resolved and verified (`node --check ui/app.js`, `uv run ruff check`, `HF_TOKEN="" uv run pytest -v`). **Approved to ship.**
