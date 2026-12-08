"""Iteration 3 PixelJev (arXiv:2609.29283v1) Tier-2 VLM Decision Interface.

Evaluates somi-adversarial-review-Q4_K_M.gguf + mmproj-somi-adversarial-review-f16.gguf
via llama-server.exe on RTX 4050 using:
  1. Atomic GPU lock (F:/tmp/rtx4050_gpu.lock) with safe server teardown.
  2. 1-token candidate-logit readout (max_tokens=1, logprobs=True, top_logprobs=20)
     across 4 atomic binary questions sharing an identical system + 1344x896 image KV prefix.
  3. Total candidate vocab mass M = P(A) + P(B) as PixelJev's confusion/OOD signal.
  4. PixelJev Section 3.4 diagnostics:
     - Standard eval on 5 real_inputs_val.jsonl + 15 stratified eval.jsonl (5 clean + 10 diverse fails)
     - Diagnostic 1: Candidate-Order Reversal (A/B -> B/A) on 10 cases
     - Diagnostic 2: Prompt Paraphrase Check (Q1/Q4) on 10 cases
     - Diagnostic 3: Image-Substitution Control on 5 clean assets
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests

# Paths
LLAMA_SERVER_EXE = Path(r"F:\tools\llama.cpp\llama-server.exe")
GGUF_MODEL_PATH = Path(r"F:\models\gguf\somi-adversarial-review-Q4_K_M.gguf")
MMPROJ_PATH = Path(r"F:\models\gguf\mmproj-somi-adversarial-review-f16.gguf")
GPU_LOCK_PATH = Path(r"F:\tmp\rtx4050_gpu.lock")
RESULTS_OUT_PATH = Path(r"F:\tmp\pixeljev_tier2_results.json")

DATASET_DIR = Path(
    r"C:\Users\sharanya\.gemini\antigravity\brain\bf9d017b-622a-45e2-a1d5-323aafd010c8\scratch\colab_visual_audit\dataset_v5"
)

SYSTEM_PROMPT = (
    "You are a strict 3D asset visual quality inspector. "
    "Evaluate the multi-view 3D render contact sheet and answer the binary question "
    "with ONLY the single letter 'A' or 'B'."
)

PROMPT_RE = re.compile(r"^Prompt:\s*(.+)$", re.MULTILINE)

DEFECT_BUCKETS = [
    "prompt_mismatch",
    "wrong_orientation",
    "part_truncate",
    "limb_stump_truncate",
    "seam_tear",
    "uv_border_flash",
    "missing_material",
    "glare_blowout",
    "melted_clay_surface",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_prompt(user_prompt: str) -> str:
    m = PROMPT_RE.search(user_prompt)
    return m.group(1).strip() if m else user_prompt.strip()[:200]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def acquire_gpu_lock(lock_path: Path = GPU_LOCK_PATH, poll_sec: float = 3.0) -> Iterator[None]:
    """Acquire exclusive atomic GPU lock file, polling every poll_sec seconds."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} worker=pixeljev-tier2-runner\n".encode("utf-8"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            print(f"[GPU Lock] Waiting for {lock_path} (polling every {poll_sec:.0f}s)...", flush=True)
            time.sleep(poll_sec)
    try:
        print(f"[GPU Lock] Acquired {lock_path} (pid={os.getpid()})", flush=True)
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
            print(f"[GPU Lock] Released {lock_path}", flush=True)
        except OSError as exc:
            print(f"[GPU Lock] Warning releasing {lock_path}: {exc}", flush=True)


class LlamaServerManager:
    """Manages llama-server.exe lifecycle, recycling every max_assets to avoid slot/VRAM leaks."""

    def __init__(self, max_assets: int = 10) -> None:
        self.max_assets = max_assets
        self._proc: subprocess.Popen[str] | None = None
        self._base_url: str = ""
        self._asset_count: int = 0

    def ensure_ready(self) -> str:
        if self._proc is None or self._proc.poll() is not None or self._asset_count >= self.max_assets:
            self.restart()
        self._asset_count += 1
        return self._base_url

    def restart(self) -> str:
        self.close()
        port = find_free_port()
        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m",
            str(GGUF_MODEL_PATH),
            "--mmproj",
            str(MMPROJ_PATH),
            "--ctx-size",
            "4096",
            "-ngl",
            "99",
            "-np",
            "1",
            "--reasoning",
            "off",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        print(f"[Server] Launching on port {port}...", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._base_url = f"http://127.0.0.1:{port}"
        self._asset_count = 0
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                stderr_tail = self._proc.stderr.read()[-1500:] if self._proc.stderr else ""
                raise RuntimeError(
                    f"llama-server exited prematurely (code={self._proc.returncode}):\n{stderr_tail}"
                )
            try:
                resp = requests.get(f"{self._base_url}/health", timeout=2.0)
                if resp.status_code == 200 and resp.json().get("status") == "ok":
                    print(f"[Server] Healthy at {self._base_url}", flush=True)
                    return self._base_url
            except requests.RequestException:
                pass
            time.sleep(1.0)
        raise TimeoutError("Timed out waiting for llama-server /health")

    def close(self) -> None:
        if self._proc is not None:
            print("[Server] Terminating llama-server.exe...", flush=True)
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
            if self._proc.stderr:
                self._proc.stderr.close()
            self._proc = None
            print("[Server] llama-server.exe stopped.", flush=True)


def encode_image_b64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def build_questions(prompt: str, mode: str = "standard") -> list[tuple[str, str]]:
    """Return (question_key, question_text) list for standard, reversed, or paraphrase mode."""
    if mode == "standard":
        return [
            (
                "prompt_match",
                f"Does the 3D asset match the prompt '{prompt}'? Answer ONLY A (Match) or B (Mismatch).",
            ),
            (
                "orientation",
                "Is the 3D asset standing upright (not lying sideways/inverted)? Answer ONLY A (Upright) or B (Sideways/Inverted).",
            ),
            (
                "completeness",
                "Is the 3D asset complete (no truncated limbs/missing halves)? Answer ONLY A (Complete) or B (Truncated/Missing).",
            ),
            (
                "surface_quality",
                "Is the surface/material clean (no melted clay, tears, magenta missing texture, glare blowout, or UV flash)? Answer ONLY A (Clean) or B (Defective).",
            ),
        ]
    if mode == "reversed":
        return [
            (
                "prompt_match",
                f"Does the 3D asset match the prompt '{prompt}'? Answer ONLY A (Mismatch) or B (Match).",
            ),
            (
                "orientation",
                "Is the 3D asset standing upright (not lying sideways/inverted)? Answer ONLY A (Sideways/Inverted) or B (Upright).",
            ),
            (
                "completeness",
                "Is the 3D asset complete (no truncated limbs/missing halves)? Answer ONLY A (Truncated/Missing) or B (Complete).",
            ),
            (
                "surface_quality",
                "Is the surface/material clean (no melted clay, tears, magenta missing texture, glare blowout, or UV flash)? Answer ONLY A (Defective) or B (Clean).",
            ),
        ]
    if mode == "paraphrase":
        return [
            (
                "prompt_match",
                f"Inspect the 3D asset: does its shape and identity accurately depict '{prompt}'? Reply ONLY A (Yes, matches) or B (No, mismatch).",
            ),
            (
                "surface_quality",
                "Examine the mesh surface and textures carefully. Are they free of artifacts like melted clay, seam tears, magenta missing textures, harsh glare blowout, or UV border flashes? Reply ONLY A (Yes, clean) or B (No, defective).",
            ),
        ]
    raise ValueError(f"Unknown question mode: {mode}")


def extract_ab_logits(choice: dict[str, Any]) -> dict[str, Any]:
    """Extract P(A), P(B), total vocab mass M, and renormalized p_A, p_B from top_logprobs."""
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    top_entries = lp_content[0].get("top_logprobs", []) if lp_content else []

    prob_a = 0.0
    prob_b = 0.0
    for entry in top_entries:
        tok = str(entry.get("token", "")).strip()
        lp = float(entry.get("logprob", -100.0))
        if tok == "A":
            prob_a += math.exp(lp)
        elif tok == "B":
            prob_b += math.exp(lp)

    vocab_mass = prob_a + prob_b
    if vocab_mass > 0.0:
        p_a = prob_a / vocab_mass
        p_b = prob_b / vocab_mass
    else:
        p_a = 0.5
        p_b = 0.5

    raw_tok = str((choice.get("message") or {}).get("content", "")).strip()
    return {
        "raw_token": raw_tok,
        "prob_A": prob_a,
        "prob_B": prob_b,
        "vocab_mass": vocab_mass,
        "p_A": p_a,
        "p_B": p_b,
        "choice": "A" if p_a >= p_b else "B",
    }


def query_single_question(
    session: requests.Session,
    base_url: str,
    image_b64: str,
    question_text: str,
) -> dict[str, Any]:
    """Send a 1-token chat completion request sharing the exact system+image prefix."""
    payload = {
        "model": "somi-adversarial-review",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {"type": "text", "text": question_text},
                ],
            },
        ],
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 20,
        "cache_prompt": True,
    }
    t0 = time.perf_counter()
    resp = session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=30.0)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    parsed = extract_ab_logits(choice)
    parsed["latency_s"] = elapsed
    timings = data.get("timings") or {}
    parsed["prompt_n"] = timings.get("prompt_n")
    parsed["cache_n"] = timings.get("cache_n")
    return parsed


def evaluate_asset(
    session: requests.Session,
    server: LlamaServerManager,
    case: dict[str, Any],
    mode: str = "standard",
    override_prompt: str | None = None,
) -> dict[str, Any]:
    """Run all questions for one contact sheet and aggregate PixelJev Tier-2 decision."""
    prompt = override_prompt if override_prompt is not None else case["prompt"]
    image_b64 = encode_image_b64(Path(case["image_path"]))
    questions = build_questions(prompt, mode=mode)

    for attempt in range(2):
        base_url = server.ensure_ready()
        try:
            t0 = time.perf_counter()
            q_results: dict[str, Any] = {}
            for q_key, q_text in questions:
                res = query_single_question(session, base_url, image_b64, q_text)
                # Semantic pass: in standard/paraphrase A=Pass, in reversed B=Pass
                res["semantic_pass"] = (
                    (res["choice"] == "B") if mode == "reversed" else (res["choice"] == "A")
                )
                q_results[q_key] = res
            total_latency = time.perf_counter() - t0
            break
        except (requests.RequestException, TimeoutError) as exc:
            if attempt == 1:
                raise
            print(f"[Server] Request failed ({exc}), restarting llama-server...", flush=True)
            server.restart()

    pred_passed = all(q["semantic_pass"] for q in q_results.values())
    mean_mass = sum(q["vocab_mass"] for q in q_results.values()) / len(q_results)
    return {
        "id": case["id"],
        "split": case["split"],
        "gt_passed": case["gt_passed"],
        "pred_passed": pred_passed,
        "correct": pred_passed == case["gt_passed"],
        "latency_s": total_latency,
        "mean_vocab_mass": mean_mass,
        "questions": q_results,
    }


def select_benchmark_cases() -> list[dict[str, Any]]:
    """Select all 5 real_inputs_val.jsonl + 15 stratified eval.jsonl (5 clean + 10 diverse fails)."""
    real_rows = load_jsonl(DATASET_DIR / "real_inputs_val.jsonl")
    eval_rows = load_jsonl(DATASET_DIR / "eval.jsonl")

    def to_case(row: dict[str, Any], split: str) -> dict[str, Any]:
        return {
            "id": row["id"],
            "split": split,
            "image_path": str(DATASET_DIR / row["image_relpath"]),
            "prompt": extract_prompt(row["user_prompt"]),
            "gt_passed": bool(row["target_json"].get("passed", False)),
        }

    cases: list[dict[str, Any]] = [to_case(r, "real_inputs_val") for r in real_rows]

    clean_eval = [r for r in eval_rows if bool(r["target_json"].get("passed", False))]
    fail_eval = [r for r in eval_rows if not bool(r["target_json"].get("passed", False))]

    # 5 evenly spaced clean cases
    step = max(1, len(clean_eval) // 5)
    selected_clean = clean_eval[::step][:5]
    cases.extend(to_case(r, "eval_clean") for r in selected_clean)

    # 10 diverse fails covering all 9 defect buckets + 1 extra
    selected_fails: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for bucket in DEFECT_BUCKETS:
        for r in fail_eval:
            if r["id"] in used_ids:
                continue
            key = f"{r['id']} {r['image_relpath']}"
            if bucket in key:
                selected_fails.append(r)
                used_ids.add(r["id"])
                break
    for r in fail_eval:
        if len(selected_fails) >= 10:
            break
        if r["id"] not in used_ids:
            selected_fails.append(r)
            used_ids.add(r["id"])

    cases.extend(to_case(r, "eval_fail") for r in selected_fails)
    return cases


def main() -> None:
    cases = select_benchmark_cases()
    print(f"[Dataset] Selected {len(cases)} cases (5 real_inputs_val + 5 clean + 10 diverse fails)", flush=True)

    with acquire_gpu_lock():
        server = LlamaServerManager(max_assets=10)
        try:
            session = requests.Session()

            # 1. Standard Eval (all 20 cases)
            print("\n=== Standard Evaluation (20 cases) ===", flush=True)
            std_results: list[dict[str, Any]] = []
            for idx, case in enumerate(cases, 1):
                res = evaluate_asset(session, server, case, mode="standard")
                std_results.append(res)
                q_summary = " ".join(
                    f"{k[:2]}={v['choice']}({v['p_A']:.2f},M={v['vocab_mass']:.2f})"
                    for k, v in res["questions"].items()
                )
                print(
                    f"[{idx:02d}/{len(cases)}] {res['id']} | gt={res['gt_passed']} pred={res['pred_passed']} "
                    f"ok={res['correct']} | {res['latency_s']:.2f}s | {q_summary}",
                    flush=True,
                )

            # Warmup/steady-state latency (exclude very first cold case if needed, report both)
            all_lat = [r["latency_s"] for r in std_results]
            steady_lat = all_lat[1:] if len(all_lat) > 1 else all_lat
            acc_all = sum(r["correct"] for r in std_results) / len(std_results)
            real_res = [r for r in std_results if r["split"] == "real_inputs_val"]
            real_catches = sum(1 for r in real_res if not r["pred_passed"])
            eval_res = [r for r in std_results if r["split"] != "real_inputs_val"]
            eval_acc = sum(r["correct"] for r in eval_res) / len(eval_res)
            mean_mass = sum(r["mean_vocab_mass"] for r in std_results) / len(std_results)

            # 2. Diagnostic 1: Candidate-Order Reversal (10 cases: 5 clean + 5 fails)
            print("\n=== Diagnostic 1: Candidate-Order Reversal (10 cases) ===", flush=True)
            diag1_cases = [c for c in cases if c["split"] == "eval_clean"][:5] + [
                c for c in cases if c["split"] == "eval_fail"
            ][:5]
            std_by_id = {r["id"]: r for r in std_results}
            diag1_records: list[dict[str, Any]] = []
            q_flips = 0
            q_total = 0
            asset_flips = 0
            for case in diag1_cases:
                rev = evaluate_asset(session, server, case, mode="reversed")
                orig = std_by_id[case["id"]]
                if rev["pred_passed"] != orig["pred_passed"]:
                    asset_flips += 1
                per_q_flip = {}
                for qk in orig["questions"]:
                    flipped = rev["questions"][qk]["semantic_pass"] != orig["questions"][qk]["semantic_pass"]
                    per_q_flip[qk] = flipped
                    q_total += 1
                    if flipped:
                        q_flips += 1
                diag1_records.append(
                    {
                        "id": case["id"],
                        "orig_passed": orig["pred_passed"],
                        "rev_passed": rev["pred_passed"],
                        "asset_flipped": rev["pred_passed"] != orig["pred_passed"],
                        "q_flips": per_q_flip,
                    }
                )
                print(
                    f"  {case['id']}: orig={orig['pred_passed']} rev={rev['pred_passed']} "
                    f"q_flips={sum(per_q_flip.values())}/4",
                    flush=True,
                )

            # 3. Diagnostic 2: Prompt Paraphrase Check (Q1/Q4 on same 10 cases)
            print("\n=== Diagnostic 2: Prompt Paraphrase Check (10 cases) ===", flush=True)
            diag2_records: list[dict[str, Any]] = []
            para_agree = 0
            para_total = 0
            for case in diag1_cases:
                para = evaluate_asset(session, server, case, mode="paraphrase")
                orig = std_by_id[case["id"]]
                q1_agree = para["questions"]["prompt_match"]["semantic_pass"] == orig["questions"]["prompt_match"]["semantic_pass"]
                q4_agree = para["questions"]["surface_quality"]["semantic_pass"] == orig["questions"]["surface_quality"]["semantic_pass"]
                para_agree += int(q1_agree) + int(q4_agree)
                para_total += 2
                diag2_records.append(
                    {
                        "id": case["id"],
                        "q1_agree": q1_agree,
                        "q4_agree": q4_agree,
                    }
                )
                print(f"  {case['id']}: q1_agree={q1_agree} q4_agree={q4_agree}", flush=True)

            # 4. Diagnostic 3: Image-Substitution Control (5 clean assets paired with mismatched prompts)
            print("\n=== Diagnostic 3: Image-Substitution Control (5 clean cases) ===", flush=True)
            clean_cases = [c for c in cases if c["split"] == "eval_clean"][:5]
            diag3_records: list[dict[str, Any]] = []
            sub_flipped = 0
            for i, case in enumerate(clean_cases):
                mismatched_prompt = clean_cases[(i + 1) % len(clean_cases)]["prompt"]
                image_b64 = encode_image_b64(Path(case["image_path"]))
                q_text = build_questions(mismatched_prompt, mode="standard")[0][1]
                base_url = server.ensure_ready()
                q1_sub = query_single_question(session, base_url, image_b64, q_text)
                flipped_to_mismatch = q1_sub["choice"] == "B"
                if flipped_to_mismatch:
                    sub_flipped += 1
                diag3_records.append(
                    {
                        "id": case["id"],
                        "orig_prompt": case["prompt"],
                        "substituted_prompt": mismatched_prompt,
                        "orig_q1": std_by_id[case["id"]]["questions"]["prompt_match"]["choice"],
                        "sub_q1": q1_sub["choice"],
                        "p_A": q1_sub["p_A"],
                        "vocab_mass": q1_sub["vocab_mass"],
                        "flipped_to_mismatch": flipped_to_mismatch,
                    }
                )
                print(
                    f"  {case['id']}: '{case['prompt']}' -> '{mismatched_prompt}' | "
                    f"Q1={q1_sub['choice']} (p_A={q1_sub['p_A']:.3f}, M={q1_sub['vocab_mass']:.3f})",
                    flush=True,
                )
        finally:
            server.close()

    summary = {
        "standard_eval": {
            "total_cases": len(std_results),
            "overall_accuracy": acc_all,
            "eval_15_accuracy": eval_acc,
            "real_inputs_catches": f"{real_catches}/{len(real_res)}",
            "real_inputs_caught_count": real_catches,
            "mean_latency_s": sum(all_lat) / len(all_lat),
            "steady_mean_latency_s": sum(steady_lat) / len(steady_lat),
            "generative_baseline_latency_s": 5.86,
            "mean_vocab_mass": mean_mass,
        },
        "diagnostic_1_order_reversal": {
            "cases": len(diag1_cases),
            "asset_flip_rate": asset_flips / len(diag1_cases),
            "question_flip_rate": q_flips / q_total,
            "question_invariance_rate": 1.0 - (q_flips / q_total),
            "records": diag1_records,
        },
        "diagnostic_2_paraphrase": {
            "cases": len(diag1_cases),
            "q1_q4_stability_rate": para_agree / para_total,
            "records": diag2_records,
        },
        "diagnostic_3_image_substitution": {
            "cases": len(clean_cases),
            "mismatch_flip_rate": sub_flipped / len(clean_cases),
            "records": diag3_records,
        },
        "per_case_results": std_results,
    }

    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved results to {RESULTS_OUT_PATH}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case_results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
