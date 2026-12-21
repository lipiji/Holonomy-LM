"""Holonomy-LM Real-Case Diverse I/O Evaluation & Side-by-Side Showcase Suite.

Evaluates ALL trained checkpoints (e.g., holonomy_full, deltanet_hybrid, mamba_hybrid, llama_rope)
side-by-side on 7 diverse real-world task categories and generates a rich Markdown report (`SHOWCASE.md`)
plus structured JSON (`showcase_results.json`):

  1. Code Generation, Bug Fixing & Execution Trace (Python)
  2. Multi-Step Math & Logical Deduction
  3. Long-Context (2,400+ tokens, >2x OOD!) Dynamic State Tracking & Retrieval in Real Code/Prose
  4. Instruction Following & Structured Output (Bullets / JSON)
  5. Technical & Scientific Knowledge Q&A
  6. Unsupervised Contradiction / Paradox Wilson Curvature Radar (Holonomy Exclusive!)
  7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6, Holonomy Exclusive!)

Usage:
  # Auto-discover all SFT checkpoints under runs/ (works on existing V3 57M OR new V3.5 135M!):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_showcase.py --runs-dir runs --bf16 --out-dir runs

  # Or specify checkpoints explicitly:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_showcase.py \
      --ckpts runs/sft_base_holonomy_full/sft_latest.pt runs/sft_base_deltanet_hybrid/sft_latest.pt runs/sft_base_llama_rope/sft_latest.pt \
      --bf16 --out-dir runs
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer
from holonomy_lm.models import HolonomyLM, ModelConfig


def _build_long_code_context(target_chars: int = 8500) -> tuple[str, list[str]]:
    """Construct a realistic ~2,400-token Python module with 4 dynamic state updates buried across the file."""
    header = (
        "# Production Telemetry & Routing Service Module\n"
        "import math\nimport time\nfrom typing import Dict, List, Optional\n\n"
        "PRIMARY_PORT = 8000\n"
        "BACKUP_PORT = 9000\n"
        "RETRY_LIMIT = 3\n\n"
    )
    filler_funcs = [
        (
            "def compute_moving_average_{i}(values: List[float], window: int = {w}) -> List[float]:\n"
            "    \"\"\"Compute sliding moving average over telemetry bucket {i}.\"\"\"\n"
            "    if not values or window <= 0:\n"
            "        return []\n"
            "    out = []\n"
            "    running = 0.0\n"
            "    for idx, val in enumerate(values):\n"
            "        running += val\n"
            "        if idx >= window:\n"
            "            running -= values[idx - window]\n"
            "        denom = min(idx + 1, window)\n"
            "        out.append(running / denom)\n"
            "    return out\n\n"
        ),
        (
            "def normalize_payload_{i}(record: Dict[str, float], scale: float = {s:.2f}) -> Dict[str, float]:\n"
            "    \"\"\"Normalize feature dictionary for service shard {i}.\"\"\"\n"
            "    total = sum(abs(v) for v in record.values()) or 1.0\n"
            "    return {{k: (v / total) * scale for k, v in record.items()}}\n\n"
        ),
        (
            "class CacheShard_{i}:\n"
            "    def __init__(self, capacity: int = {c}):\n"
            "        self.capacity = capacity\n"
            "        self.store: Dict[str, str] = {{}}\n\n"
            "    def put(self, key: str, value: str) -> None:\n"
            "        if len(self.store) >= self.capacity and key not in self.store:\n"
            "            oldest = next(iter(self.store))\n"
            "            del self.store[oldest]\n"
            "        self.store[key] = value\n\n"
        ),
    ]
    parts = [header]
    cur_len = len(header)
    idx = 0
    milestones = [
        (0.25, "# Migration Phase 1: Swap primary and backup ports\nPRIMARY_PORT, BACKUP_PORT = BACKUP_PORT, PRIMARY_PORT\n\n"),
        (0.55, "# Migration Phase 2: Upgrade PRIMARY_PORT to TLS endpoint 8443\nPRIMARY_PORT = 8443\nRETRY_LIMIT = 5\n\n"),
        (0.82, "# Migration Phase 3: Upgrade BACKUP_PORT to 9443\nBACKUP_PORT = 9443\n\n"),
    ]
    m_ptr = 0
    while cur_len < target_chars:
        frac = cur_len / max(target_chars, 1)
        if m_ptr < len(milestones) and frac >= milestones[m_ptr][0]:
            parts.append(milestones[m_ptr][1])
            cur_len += len(milestones[m_ptr][1])
            m_ptr += 1
        tmpl = filler_funcs[idx % len(filler_funcs)]
        block = tmpl.format(i=idx + 1, w=3 + (idx % 7), s=1.0 + 0.1 * (idx % 5), c=64 + 16 * (idx % 4))
        parts.append(block)
        cur_len += len(block)
        idx += 1
    while m_ptr < len(milestones):
        parts.append(milestones[m_ptr][1])
        m_ptr += 1

    code_doc = "".join(parts)
    return code_doc, ["8443", "9443"]


def _build_long_prose_context(target_chars: int = 9200) -> tuple[str, list[str]]:
    """Construct a realistic ~2,500-token engineering log with mid-document state updates."""
    header = (
        "PROJECT ATLAS — CHRONOLOGICAL ENGINEERING LOG\n"
        "Week 1: Project Atlas launched with Dr. Maya Patel appointed as Lead Engineer. "
        "Initial production cluster was provisioned in region us-east with 32 compute nodes.\n\n"
    )
    filler_entries = [
        (
            "Week {w}: Completed benchmark sweep #{w} on distributed storage throughput. "
            "Disk I/O latency stabilized around {lat} ms under peak batch ingestion, and team reviewers "
            "signed off on automated regression alerts for nightly builds.\n\n"
        ),
        (
            "Week {w}: Refactored telemetry serialization pipeline to reduce memory copies during "
            "checkpoint rotation. Integration tests across {nodes} worker containers passed without error.\n\n"
        ),
        (
            "Week {w}: Conducted security audit of internal RPC certificates and rotated service tokens. "
            "Documentation for deployment runbooks was updated to cover failover verification procedures.\n\n"
        ),
    ]
    parts = [header]
    cur_len = len(header)
    w = 2
    inserted_lead = False
    inserted_region = False
    while cur_len < target_chars:
        frac = cur_len / max(target_chars, 1)
        if not inserted_lead and frac >= 0.40:
            ev = (
                f"Week {w}: Leadership transition update — Dr. Maya Patel moved to advisory board; "
                "Dr. Kenji Sato officially took over as the new Lead Engineer of Project Atlas.\n\n"
            )
            parts.append(ev)
            cur_len += len(ev)
            inserted_lead = True
            w += 1
            continue
        if not inserted_region and frac >= 0.72:
            ev = (
                f"Week {w}: Infrastructure migration complete — Project Atlas moved its primary "
                "deployment region from us-east to eu-central to comply with latency targets.\n\n"
            )
            parts.append(ev)
            cur_len += len(ev)
            inserted_region = True
            w += 1
            continue
        tmpl = filler_entries[w % len(filler_entries)]
        entry = tmpl.format(w=w, lat=12 + (w % 9), nodes=16 + (w % 5) * 8)
        parts.append(entry)
        cur_len += len(entry)
        w += 1
    return "".join(parts), ["Kenji Sato", "eu-central"]


def build_showcase_cases(long_ctx_chars: int = 8500) -> list[dict]:
    long_code, code_expected = _build_long_code_context(target_chars=long_ctx_chars)
    long_prose, prose_expected = _build_long_prose_context(target_chars=int(long_ctx_chars * 1.08))

    return [
        # 1. Code Generation, Bug Fixing & Execution Trace
        {
            "id": "code_palindrome",
            "category": "1. Code Generation & Debugging",
            "title": "Python Function: Palindrome Checker",
            "instruction": "Write a Python function `is_palindrome(text)` that checks whether a string reads the same forwards and backwards, ignoring spaces and capitalization. Include a short example.",
            "input": "",
            "expected_keywords": ["def is_palindrome", "return"],
            "reference_answer": "def is_palindrome(text: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]",
        },
        {
            "id": "code_bugfix",
            "category": "1. Code Generation & Debugging",
            "title": "Python Debugging: Off-by-One Loop",
            "instruction": "Find and fix the bug in the following Python function, and explain why it fails.",
            "input": "def sum_list(nums):\n    total = 0\n    for i in range(1, len(nums)):\n        total += nums[i]\n    return total",
            "expected_keywords": ["0", "range(len"],
            "reference_answer": "The loop starts at index 1 instead of 0, skipping the first element nums[0]. Fix: use `for i in range(len(nums)):` or `for x in nums:`.",
        },
        {
            "id": "code_trace",
            "category": "1. Code Generation & Debugging",
            "title": "Python Variable State Execution Trace",
            "instruction": "Trace the following Python code step by step and give the exact final printed values of x and y.",
            "input": "x = 5\ny = 12\nx, y = y, x + y\nx = x * 2\nprint(x, y)",
            "expected_keywords": ["24", "17"],
            "reference_answer": "After `x, y = y, x + y`, x = 12 and y = 17. After `x = x * 2`, x = 24. Final output: 24 17.",
            "tt_scale_test": True,
        },
        # 2. Multi-Step Math & Logical Deduction
        {
            "id": "math_bakery",
            "category": "2. Multi-Step Math & Logic",
            "title": "Multi-Step Arithmetic Word Problem",
            "instruction": "Solve step by step:\nA bakery makes 24 croissants per hour. It bakes for 3 hours, sells 50 croissants, and packs the remaining croissants into boxes of 2. How many boxes are filled?",
            "input": "",
            "expected_keywords": ["11"],
            "reference_answer": "Total baked = 24 * 3 = 72. Remaining = 72 - 50 = 22. Boxes = 22 / 2 = 11.\n#### 11",
            "tt_scale_test": True,
        },
        {
            "id": "logic_order",
            "category": "2. Multi-Step Math & Logic",
            "title": "Transitive Relational Deduction",
            "instruction": "Alice is taller than Bob. Bob is taller than Carol. David is taller than Alice. Who is the shortest and who is the tallest? Show the full ranking from shortest to tallest.",
            "input": "",
            "expected_keywords": ["Carol", "David"],
            "reference_answer": "Shortest: Carol. Tallest: David. Ranking from shortest to tallest: Carol < Bob < Alice < David.",
            "tt_scale_test": True,
        },
        {
            "id": "logic_syllogism",
            "category": "2. Multi-Step Math & Logic",
            "title": "Deductive Syllogism",
            "instruction": "All servers in Cluster B run Linux. Every Linux machine in the lab uses SSH keys for login. Server-9 is in Cluster B. Does Server-9 use SSH keys? Explain concisely.",
            "input": "",
            "expected_keywords": ["Yes", "Linux"],
            "reference_answer": "Yes. Because Server-9 is in Cluster B, it runs Linux, and since every Linux machine uses SSH keys, Server-9 uses SSH keys.",
        },
        # 3. Long-Context (>2x OOD!) Dynamic State Tracking & Retrieval
        {
            "id": "long_code_state",
            "category": "3. Long-Context (>2K OOD) State Tracking",
            "title": "2.4K-Token Python Module Dynamic Variable Tracking",
            "instruction": "Read the entire Python module carefully. Tracking all swaps and reassignments, what are the final values of PRIMARY_PORT and BACKUP_PORT?",
            "input": long_code,
            "expected_keywords": code_expected,
            "reference_answer": "After all migration phases, PRIMARY_PORT = 8443 and BACKUP_PORT = 9443.",
        },
        {
            "id": "long_prose_update",
            "category": "3. Long-Context (>2K OOD) State Tracking",
            "title": "2.5K-Token Engineering Log Dynamic Fact Tracking",
            "instruction": "Based on the full chronological log above, who is the CURRENT Lead Engineer of Project Atlas and what is its CURRENT primary deployment region?",
            "input": long_prose,
            "expected_keywords": prose_expected,
            "reference_answer": "The current Lead Engineer is Dr. Kenji Sato and the current deployment region is eu-central.",
        },
        # 4. Instruction Following & Structured Output
        {
            "id": "inst_bullets",
            "category": "4. Instruction Following & Formatting",
            "title": "3-Bullet Technical Summary",
            "instruction": "Summarize the following paragraph into exactly 3 short bullet points.",
            "input": (
                "Modern electric grids must balance power supply and demand every second. "
                "Solar and wind generation reduce carbon emissions dramatically, yet their output varies with weather. "
                "Grid-scale lithium batteries and pumped hydro storage absorb excess daytime energy and release it during evening peaks."
            ),
            "expected_keywords": ["-", "grid"],
            "reference_answer": "- Electric grids require continuous balance between supply and demand.\n- Solar and wind lower carbon emissions but fluctuate with weather.\n- Batteries and pumped hydro store surplus energy for peak demand.",
        },
        {
            "id": "inst_json",
            "category": "4. Instruction Following & Formatting",
            "title": "Structured JSON Extraction",
            "instruction": "Extract the person's name, role, and city from the text and output ONLY a valid JSON object with keys `name`, `role`, and `city`.",
            "input": "Elena Rostova works as a Robotics Engineer based in Zurich.",
            "expected_keywords": ["Elena Rostova", "Robotics Engineer", "Zurich", "{"],
            "reference_answer": "{\"name\": \"Elena Rostova\", \"role\": \"Robotics Engineer\", \"city\": \"Zurich\"}",
        },
        # 5. Technical & Scientific Knowledge Q&A
        {
            "id": "qa_ds",
            "category": "5. Technical & Scientific Q&A",
            "title": "Algorithms: Hash Table vs Binary Search Tree",
            "instruction": "Compare a hash table and a balanced binary search tree in terms of average lookup time complexity and key ordering.",
            "input": "",
            "expected_keywords": ["O(1)", "O(log"],
            "reference_answer": "A hash table offers O(1) average lookup time but stores keys unordered, whereas a balanced binary search tree has O(log n) lookup time and maintains keys in sorted order.",
        },
        {
            "id": "qa_network",
            "category": "5. Technical & Scientific Q&A",
            "title": "Systems: TCP Three-Way Handshake",
            "instruction": "Explain the three steps of the TCP three-way handshake clearly and concisely.",
            "input": "",
            "expected_keywords": ["SYN", "ACK"],
            "reference_answer": "1. Client sends SYN. 2. Server replies with SYN-ACK. 3. Client sends ACK to establish the connection.",
        },
    ]


def build_paradox_pairs() -> list[dict]:
    """Paired consistent vs paradoxical/corrupted inputs for Holonomy Wilson Curvature Radar."""
    return [
        {
            "id": "paradox_timeline",
            "title": "Temporal Contradiction Radar (Natural Language)",
            "clean_text": (
                "Dr. Lin boarded her morning flight to Tokyo on Monday and checked into her hotel that evening. "
                "On Tuesday afternoon she presented her research paper at the international physics conference "
                "and answered questions from colleagues. On Wednesday morning she packed her notes, took the "
                "airport express train, and flew safely back home to Boston."
            ),
            "paradox_text": (
                "Dr. Lin boarded her morning flight to Tokyo on Monday and checked into her hotel that evening. "
                "However, long before ever buying a ticket or flying to Japan, she had already finished her "
                "Wednesday return flight back home from Tokyo on Sunday night while still standing inside the "
                "conference hall that had not yet opened."
            ),
            "question": "Does the passage contain a logical contradiction? Answer Yes or No and explain briefly.",
        },
        {
            "id": "paradox_code",
            "title": "Structural Coherence Radar (Python Code)",
            "clean_text": (
                "def compute_factorial(n: int) -> int:\n"
                "    if n < 0:\n"
                "        raise ValueError('n must be non-negative')\n"
                "    result = 1\n"
                "    for k in range(2, n + 1):\n"
                "        result *= k\n"
                "    return result\n\n"
                "def test_factorial():\n"
                "    assert compute_factorial(0) == 1\n"
                "    assert compute_factorial(5) == 120\n"
            ),
            "paradox_text": (
                "    return result\n"
                "def compute_factorial(n: int) -> int:\n"
                "        result *= k\n"
                "    assert compute_factorial(5) == 120\n"
                "    if n < 0:\n"
                "    for k in range(2, n + 1):\n"
                "        raise ValueError('n must be non-negative')\n"
                "    result = 1\n"
                "def test_factorial():\n"
                "    assert compute_factorial(0) == 1\n"
            ),
            "question": "Is this Python code syntactically and logically valid? Explain briefly.",
        },
    ]


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> tuple[HolonomyLM, HolonomyTokenizer, dict]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    cfg.use_checkpoint = False
    model = HolonomyLM(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    tok = HolonomyTokenizer.from_meta(ckpt.get("tokenizer_meta", {"byte_level": False}))
    return model, tok, ckpt


def format_prompt(tok: HolonomyTokenizer, stage: str, instruction: str, inp: str = "") -> list[int]:
    if stage == "sft":
        return tok.format_sft_prompt(instruction, inp)
    if inp.strip():
        txt = f"{inp.strip()}\n\nQuestion: {instruction.strip()}\nAnswer:"
    else:
        txt = f"Question: {instruction.strip()}\nAnswer:"
    return [tok.special.bos_id] + tok.encode(txt)


@torch.no_grad()
def score_reference_ppl(
    model: HolonomyLM,
    tok: HolonomyTokenizer,
    stage: str,
    instruction: str,
    inp: str,
    reference: str,
    device: torch.device,
    amp_enabled: bool,
    think_steps_override: int | None = None,
) -> tuple[float, float]:
    """Compute exact conditional PPL of reference answer given prompt + avg think steps used."""
    p_ids = format_prompt(tok, stage, instruction, inp)
    r_ids = tok.encode(reference.strip()) + ([tok.special.turn_end_id, tok.special.eos_id] if stage == "sft" else [tok.special.eos_id])
    full_ids = p_ids + r_ids
    labels = [-100] * len(p_ids) + r_ids
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    y = torch.tensor([labels], dtype=torch.long, device=device)
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        out = model(x, labels=y, wilson_weight=0.0, ponder_weight=0.0, think_steps_override=think_steps_override)
    ce = float(out["ce_loss"].item())
    return round(math.exp(min(ce, 20.0)), 3), round(out["think_stats"]["think_depth_mean"], 3)


def discover_checkpoints(runs_dir: Path) -> list[Path]:
    sfts = sorted(runs_dir.glob("sft_*/sft_latest.pt"))
    if sfts:
        return sfts
    return sorted(runs_dir.glob("base_*/base_latest.pt"))


def check_keyword_hits(response: str, keywords: list[str]) -> tuple[int, int]:
    low = response.lower()
    hits = sum(1 for kw in keywords if kw.lower() in low)
    return hits, len(keywords)


def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM 7-Category Real-Case Diverse I/O Showcase")
    p.add_argument("--runs-dir", type=str, default="runs", help="Directory to auto-discover checkpoints")
    p.add_argument("--ckpts", nargs="*", default=None, help="Explicit checkpoint paths (overrides --runs-dir)")
    p.add_argument("--max-new-tokens", type=int, default=140)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    p.add_argument("--long-ctx-chars", type=int, default=8500, help="Approx char length for >2K OOD long-context cases")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out-dir", type=str, default="runs")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    ckpt_paths = [Path(c) for c in args.ckpts] if args.ckpts else discover_checkpoints(Path(args.runs_dir))
    if not ckpt_paths:
        print(f"[ERROR] No checkpoints found under '{args.runs_dir}'. Pass --ckpts explicitly.")
        sys.exit(1)

    cases = build_showcase_cases(long_ctx_chars=args.long_ctx_chars)
    paradox_pairs = build_paradox_pairs()

    report: dict = {
        "device": str(device),
        "max_new_tokens": args.max_new_tokens,
        "rep_penalty": args.rep_penalty,
        "models": {},
        "cases": [],
        "paradox_radar": [],
        "test_time_scaling": [],
    }

    # Initialize case containers
    for c in cases:
        report["cases"].append({
            "id": c["id"],
            "category": c["category"],
            "title": c["title"],
            "instruction": c["instruction"],
            "input_preview": (c["input"][:280] + f"\n... [total {len(c['input'])} chars]") if len(c["input"]) > 320 else c["input"],
            "expected_keywords": c["expected_keywords"],
            "reference_answer": c["reference_answer"],
            "outputs": {},
        })
    for pp in paradox_pairs:
        report["paradox_radar"].append({
            "id": pp["id"],
            "title": pp["title"],
            "question": pp["question"],
            "results": {},
        })

    # Evaluate one model at a time to stay ultra-light on shared GPU VRAM
    for ckpt_path in ckpt_paths:
        model, tok, ckpt = load_ckpt_model(ckpt_path, device)
        arch = model.cfg.arch
        stage = ckpt.get("stage", "sft")
        run_tag = ckpt_path.parent.name
        n_params = model.num_parameters()
        print(f"\n>>> [Showcase] Evaluating {run_tag} ({arch}, {stage}, {n_params:,} params)...")

        total_hits = 0
        total_kw = 0
        long_hits = 0
        long_kw = 0
        ref_ppls = []

        # Categories 1..5: Diverse generation + reference conditional PPL
        for idx, c in enumerate(cases):
            p_ids = format_prompt(tok, stage, c["instruction"], c["input"])
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                gen_ids = model.generate(
                    p_tensor,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    eos_token_id=tok.special.eos_id,
                    repetition_penalty=args.rep_penalty,
                )
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            resp = tok.decode(gen_ids[0, p_tensor.shape[1] :].tolist()).strip()
            hits, n_kw = check_keyword_hits(resp, c["expected_keywords"])
            ref_ppl, avg_steps = score_reference_ppl(
                model, tok, stage, c["instruction"], c["input"], c["reference_answer"], device, amp_enabled
            )
            total_hits += hits
            total_kw += n_kw
            if c["id"].startswith("long_"):
                long_hits += hits
                long_kw += n_kw
            ref_ppls.append(ref_ppl)

            report["cases"][idx]["outputs"][run_tag] = {
                "arch": arch,
                "prompt_tokens": len(p_ids),
                "response": resp,
                "kw_hits": f"{hits}/{n_kw}",
                "ref_ppl": ref_ppl,
                "avg_think_steps": avg_steps,
                "gen_ms": gen_ms,
            }

        # Category 6: Contradiction / Paradox Curvature Radar + Textual Judgment
        for p_idx, pp in enumerate(paradox_pairs):
            c_ids = torch.tensor([[tok.special.bos_id] + tok.encode(pp["clean_text"])], dtype=torch.long, device=device)
            x_ids = torch.tensor([[tok.special.bos_id] + tok.encode(pp["paradox_text"])], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                d_clean = model.diagnose_curvature(c_ids)
                d_para = model.diagnose_curvature(x_ids)
                q_ids = torch.tensor([format_prompt(tok, stage, pp["question"], pp["paradox_text"])], dtype=torch.long, device=device)
                g_para = model.generate(
                    q_ids, max_new_tokens=80, temperature=0.0, eos_token_id=tok.special.eos_id, repetition_penalty=args.rep_penalty
                )
            resp_para = tok.decode(g_para[0, q_ids.shape[1] :].tolist()).strip()
            c_k = d_clean["mean_curvature"]
            p_k = d_para["mean_curvature"]
            pct = round(100.0 * (p_k - c_k) / max(c_k, 1e-6), 1) if c_k > 1e-6 else 0.0
            report["paradox_radar"][p_idx]["results"][run_tag] = {
                "arch": arch,
                "clean_kappa": round(c_k, 5),
                "paradox_kappa": round(p_k, 5),
                "delta_pct": pct,
                "clean_rot_gate": round(d_clean.get("mean_rot_gate", 0.0), 4),
                "paradox_rot_gate": round(d_para.get("mean_rot_gate", 0.0), 4),
                "clean_think": round(d_clean["think_stats"]["think_depth_mean"], 3),
                "paradox_think": round(d_para["think_stats"]["think_depth_mean"], 3),
                "judgment": resp_para,
            }

        # Category 7: Zero-CoT Test-Time Latent Compute Scaling (K=1 vs 3 vs 6)
        if model.eq_block is not None:
            for c in cases:
                if not c.get("tt_scale_test"):
                    continue
                tt_entry = {"run": run_tag, "arch": arch, "case_id": c["id"], "title": c["title"], "depths": {}}
                p_ids = format_prompt(tok, stage, c["instruction"], c["input"])
                p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
                for K in (1, 3, 6):
                    r_ppl, st_used = score_reference_ppl(
                        model, tok, stage, c["instruction"], c["input"], c["reference_answer"],
                        device, amp_enabled, think_steps_override=K
                    )
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        g_k = model.generate(
                            p_tensor, max_new_tokens=96, temperature=0.0,
                            eos_token_id=tok.special.eos_id, think_steps_override=K, repetition_penalty=args.rep_penalty
                        )
                    resp_k = tok.decode(g_k[0, p_tensor.shape[1] :].tolist()).strip()
                    tt_entry["depths"][str(K)] = {
                        "ref_ppl": r_ppl,
                        "avg_steps": st_used,
                        "response": resp_k,
                    }
                report["test_time_scaling"].append(tt_entry)

        geo_mean_ppl = round(math.exp(sum(math.log(max(x, 1e-3)) for x in ref_ppls) / max(len(ref_ppls), 1)), 3)
        report["models"][run_tag] = {
            "arch": arch,
            "stage": stage,
            "params": n_params,
            "d_ff": model.cfg.d_ff,
            "overall_kw_hits": f"{total_hits}/{total_kw}",
            "overall_kw_pct": round(100.0 * total_hits / max(total_kw, 1), 1),
            "long_ctx_kw_hits": f"{long_hits}/{long_kw}",
            "mean_ref_ppl": geo_mean_ppl,
        }

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Render rich Markdown SHOWCASE.md
    md = ["# Holonomy-LM Diverse Real-Case I/O Showcase Report\n"]
    md.append("## 0. Overall Multi-Task Scorecard\n")
    md.append("| Model Run | Arch | Params | `d_ff` | Mean Ref PPL (12 cases, ↓) | Keyword Accuracy (All) | Long-Ctx (>2K OOD) Hits |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for run_tag, info in report["models"].items():
        md.append(
            f"| `{run_tag}` | `{info['arch']}` | {info['params']:,} | {info['d_ff']} | "
            f"**{info['mean_ref_ppl']:.2f}** | {info['overall_kw_hits']} ({info['overall_kw_pct']}%) | {info['long_ctx_kw_hits']} |"
        )
    md.append("")

    cur_cat = None
    for c in report["cases"]:
        if c["category"] != cur_cat:
            cur_cat = c["category"]
            md.append(f"---\n\n## {cur_cat}\n")
        md.append(f"### Case `{c['id']}` — {c['title']}\n")
        md.append(f"- **Instruction**: {c['instruction']}")
        if c["input_preview"]:
            md.append(f"- **Input**:\n```text\n{c['input_preview']}\n```")
        md.append(f"- **Expected Keywords**: `{c['expected_keywords']}`\n")
        md.append("| Model | Prompt Toks | Ref PPL (↓) | Hits | Think Steps | Generated Output |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for run_tag, o in c["outputs"].items():
            clean_resp = o["response"].replace("\n", " ⏎ ").replace("|", "\\|")
            if len(clean_resp) > 360:
                clean_resp = clean_resp[:360] + "..."
            th = f"{o['avg_think_steps']:.2f}" if o["avg_think_steps"] > 0 else "—"
            md.append(
                f"| `{o['arch']}` | {o['prompt_tokens']} | **{o['ref_ppl']:.2f}** | {o['kw_hits']} | {th} | {clean_resp} |"
            )
        md.append("")

    md.append("---\n\n## 6. Unsupervised Contradiction / Paradox Curvature Radar (Holonomy Exclusive)\n")
    for pr in report["paradox_radar"]:
        md.append(f"### `{pr['id']}` — {pr['title']}\n")
        md.append("| Model | Clean $\\kappa$ | Paradox $\\kappa$ | Curvature $\\Delta\\%$ | Think (Clean → Paradox) | Paradox Judgment |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for run_tag, r in pr["results"].items():
            c_s = f"{r['clean_kappa']:.5f}" if r["clean_kappa"] > 0 else "—"
            p_s = f"{r['paradox_kappa']:.5f}" if r["paradox_kappa"] > 0 else "—"
            d_s = f"**{r['delta_pct']:+.1f}%**" if r["clean_kappa"] > 0 else "—"
            t_s = f"{r['clean_think']:.2f} → {r['paradox_think']:.2f}" if r["clean_think"] > 0 else "—"
            j_s = r["judgment"].replace("\n", " ⏎ ").replace("|", "\\|")[:240]
            md.append(f"| `{r['arch']}` | {c_s} | {p_s} | {d_s} | {t_s} | {j_s} |")
        md.append("")

    if report["test_time_scaling"]:
        md.append("---\n\n## 7. Zero-CoT Test-Time Latent Compute Scaling (K = 1 vs 3 vs 6)\n")
        md.append("| Model | Case | K=1 Ref PPL (steps) | K=3 Ref PPL (steps) | K=6 Ref PPL (steps) | K=6 Output Preview |")
        md.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
        for tt in report["test_time_scaling"]:
            d1, d3, d6 = tt["depths"]["1"], tt["depths"]["3"], tt["depths"]["6"]
            prev = d6["response"].replace("\n", " ⏎ ").replace("|", "\\|")[:220]
            md.append(
                f"| `{tt['arch']}` | `{tt['case_id']}` | {d1['ref_ppl']:.2f} ({d1['avg_steps']:.2f}) | "
                f"{d3['ref_ppl']:.2f} ({d3['avg_steps']:.2f}) | **{d6['ref_ppl']:.2f}** ({d6['avg_steps']:.2f}) | {prev} |"
            )
        md.append("")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "showcase_results.json"
    md_path = out_dir / "SHOWCASE.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[DONE] Saved JSON -> {json_path.resolve()}")
    print(f"[DONE] Saved Markdown Showcase -> {md_path.resolve()}")


if __name__ == "__main__":
    main()
