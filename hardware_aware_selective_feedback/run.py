"""Run the real LayerSkip model with measured request-level joint selection.

The inference engine, selector, measurement, and experiment live in this package.
The attributed LayerSkip helper is vendored here under its source license.
"""

import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "layerskip" / "cache"
os.environ["HF_HUB_CACHE"] = str(CACHE / "hub")
# Use the existing local login path if present, otherwise Hugging Face's
# ordinary machine login. Never open or print either credential here.
if (
    (CACHE / "token").exists()
    and "HF_TOKEN" not in os.environ
    and "HF_TOKEN_PATH" not in os.environ
):
    os.environ["HF_TOKEN_PATH"] = str(CACHE / "token")
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import gzip
import hashlib
import json
import random
import statistics
import time
from contextlib import ExitStack
from dataclasses import asdict
from urllib.request import Request, urlopen

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, LlamaForCausalLM

from hardware_aware_selective_feedback import (
    baseline_selection,
    controller_study,
    cost_ledger,
    protocol,
    publication,
    quality,
    run_manifest,
)
from hardware_aware_selective_feedback.del_comparison import compare_policies, comparison_markdown
from hardware_aware_selective_feedback.del_policy import DELConfig, generate_del
from hardware_aware_selective_feedback.engine import generate, native_greedy
from hardware_aware_selective_feedback.gpu_clocks import pinned_gpu
from hardware_aware_selective_feedback.graph_drafter import GraphDrafter
from hardware_aware_selective_feedback.measurement import Meter
from hardware_aware_selective_feedback.selector import (
    Action,
    CostBandit,
    Exp3Bandit,
    Selector,
    ThompsonBandit,
)
from hardware_aware_selective_feedback.stopping import StopCriteria, visible_text

# Task stop strings (lm-evaluation-harness conventions). Applied identically to
# every decoder through the committed-output stopping contract, so requests end
# at a realistic answer boundary instead of always exhausting --tokens.
TASK_STOP_STRINGS = {
    "gsm8k": ("Question:", "\n\n\n"),
    "humaneval": ("\nclass", "\ndef", "\n#", "\nif", "\nprint"),
}


def task_stop_criteria(dataset, eos, limit):
    return StopCriteria(
        eos_token_ids=tuple(eos),
        stop_strings=TASK_STOP_STRINGS.get(dataset, ()),
        max_tokens=limit,
    )

DEFAULT_MODEL = "facebook/layerskip-llama3.2-1B"
DEFAULT_REVISION = "81deb0f88734409cca506bcefcfb5c6bd2667565"
# Generalisation runs (e.g. facebook/layerskip-llama2-7B on a 16 GB GPU) set
# LAYERSKIP_MODEL / LAYERSKIP_REVISION; the resolved snapshot hash is recorded.
MODEL = os.environ.get("LAYERSKIP_MODEL", DEFAULT_MODEL)
REVISION = os.environ.get(
    "LAYERSKIP_REVISION", DEFAULT_REVISION if MODEL == DEFAULT_MODEL else "main"
)
DATASETS = {
    "gsm8k": (
        "openai/grade-school-math",
        "grade_school_math/data/{}.jsonl",
        "3101c7d5072418e28b9008a6636bde82a006892c",
        "MIT",
    ),
    "humaneval": (
        "openai/human-eval",
        "data/HumanEval.jsonl.gz",
        "6d43fb980f9fee3c892a914eda09951f772ad10d",
        "MIT",
    ),
}
SHORT_PROMPT_TOKENS = 64  # prompt-context boundary for the context-aware selector
MAX_PROMPT_TOKENS = 192  # prompts are truncated to this many tokens


def resolve_dtype(precision, device):
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        # Intel Arc (XPU) supports FP16 matmuls; CPU FP16 is too slow to be meaningful.
        if device not in ("cuda", "xpu"):
            raise ValueError("FP16 is currently supported only on CUDA and Intel XPU")
        return torch.float16
    raise ValueError(f"Unsupported precision: {precision}")


def source_file(name, split=""):
    repo, path_pattern, revision, license_name = DATASETS[name]
    directory = CACHE / "research_datasets" / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.exists():
        cached = json.loads(manifest.read_text(encoding="utf-8"))
        if cached["revision"] != revision:
            raise ValueError(f"Cached {name} revision differs from pinned revision")
    else:
        manifest.write_text(
            json.dumps(
                {
                    "repo": repo,
                    "revision": revision,
                    "license": license_name,
                    "source": f"https://github.com/{repo}",
                }
            ),
            encoding="utf-8",
        )
    path = path_pattern.format(split) if name == "gsm8k" else path_pattern
    destination = directory / Path(path).name
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
    if not destination.exists():
        with urlopen(
            Request(url, headers={"User-Agent": "energy-inference-research"}), timeout=90
        ) as response:
            destination.write_bytes(response.read())
    raw = destination.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if name == "humaneval":
        raw = gzip.decompress(raw)
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    return records, {"source": url, "sha256": digest, "revision": revision, "license": license_name}


def load_prompts(calibration, test, seed):
    if min(calibration, test) < 1:
        raise ValueError("Need positive calibration and test counts")
    train, train_meta = source_file("gsm8k", "train")
    held, held_meta = source_file("gsm8k", "test")
    code, code_meta = source_file("humaneval")
    rng = random.Random(seed)
    train = list(enumerate(train))
    held = list(enumerate(held))
    rng.shuffle(train)
    rng.shuffle(held)
    rng.shuffle(code)
    if len(train) < calibration or len(held) < test or len(code) < calibration + test:
        raise ValueError("Insufficient dataset records")
    calibration_rows = [
        {
            "id": f"gsm8k-train-{i}",
            "dataset": "gsm8k",
            "text": "Question: " + row["question"] + "\nAnswer:",
            "answer": row["answer"],
        }
        for i, row in train[:calibration]
    ]
    test_rows = [
        {
            "id": f"gsm8k-test-{i}",
            "dataset": "gsm8k",
            "text": "Question: " + row["question"] + "\nAnswer:",
            "answer": row["answer"],
        }
        for i, row in held[:test]
    ]
    calibration_rows += [
        {
            "id": row["task_id"],
            "dataset": "humaneval",
            "text": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        }
        for row in code[:calibration]
    ]
    test_rows += [
        {
            "id": row["task_id"],
            "dataset": "humaneval",
            "text": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        }
        for row in code[calibration : calibration + test]
    ]
    rng.shuffle(calibration_rows)
    rng.shuffle(test_rows)
    return (
        calibration_rows,
        test_rows,
        {
            "gsm8k_train": train_meta,
            "gsm8k_test": held_meta,
            "humaneval": code_meta,
            "seed": seed,
            "split": "disjoint GSM8K train/test; disjoint shuffled HumanEval IDs",
            "use": "prompt workloads only; no answer or executable-code quality scoring",
        },
    )


def load_model(device, precision="fp32", quantize=None, attn="auto", compile_model=False):
    """Load the pinned LayerSkip model with optional quantization and compile.

    quantize: None | 'int8' | 'int4'  — bitsandbytes precision (CUDA only)
    attn:     'auto' | 'sdpa' | 'eager' | 'flash_attention_2'
              'auto' selects sdpa on CUDA, eager elsewhere.
    compile_model: wrap with torch.compile(mode='reduce-overhead') after load.
    """
    if quantize and device != "cuda":
        raise ValueError("Quantization (int4/int8) requires CUDA")
    if quantize:
        try:
            import bitsandbytes  # noqa: F401  — presence check
        except ImportError:
            raise RuntimeError("bitsandbytes is not installed. Run: pip install bitsandbytes")
    dtype = resolve_dtype(precision, device)
    snapshot = CACHE / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    if not (snapshot / "model.safetensors").exists():
        try:
            snapshot = Path(
                snapshot_download(
                    repo_id=MODEL,
                    revision=REVISION,
                    cache_dir=str(CACHE / "hub"),
                    allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "*.tiktoken"],
                )
            )
        except Exception as error:
            raise RuntimeError(
                "Pinned LayerSkip download failed; use a Hugging Face account "
                "with checkpoint access and run hf auth login"
            ) from error
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    # Attention backend: sdpa uses fused kernels on CUDA (~5-10% latency),
    # but requires re-verifying token matches after switching.
    if attn == "auto":
        attn_impl = "sdpa" if device == "cuda" else "eager"
    else:
        attn_impl = attn
    # Build keyword args for quantization.
    quant_kwargs = {}
    if quantize == "int8":
        quant_kwargs["load_in_8bit"] = True
    elif quantize == "int4":
        quant_kwargs["load_in_4bit"] = True
        quant_kwargs["bnb_4bit_compute_dtype"] = dtype
        quant_kwargs["bnb_4bit_quant_type"] = "nf4"
        quant_kwargs["bnb_4bit_use_double_quant"] = True
    model = LlamaForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        **quant_kwargs,
    )
    if not quantize:
        # bitsandbytes places the model on the target device during load;
        # for unquantized models we move it explicitly.
        model = model.eval().to(device)
    else:
        model = model.eval()
    if compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile requires PyTorch >= 2.0")
        # reduce-overhead removes per-step kernel-launch cost (~5-10% latency).
        # fullgraph=False because the speculative path has dynamic control flow.
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
    return model, tokenizer, snapshot.name


def build_graph_drafters(model, depths, token_limit, max_draft_length):
    """One static-cache drafter per draft depth, sized for the longest request."""
    max_len = MAX_PROMPT_TOKENS + token_limit + max_draft_length + 1
    return {depth: GraphDrafter(model, depth, max_len) for depth in sorted(set(depths)) if depth}


def first_divergence(tokens, reference):
    """Index of the first differing token (or the shorter length if one is a prefix)."""
    return next(
        (i for i, (a, b) in enumerate(zip(tokens, reference, strict=False)) if a != b),
        min(len(tokens), len(reference)),
    )


def run_one(
    model,
    meter,
    prompt,
    token_limit,
    action,
    eos,
    reference=None,
    adaptive_drafts=False,
    graph_drafters=None,
    stop_on_mismatch=True,
    observer_period=1,
    stop_criteria=None,
    tokenizer=None,
    min_seconds=0.0,
):
    active_exits = tuple(d for d in action.observations if d != action.depth)
    # Observer hooks do not fire inside the graphed draft step, so observed
    # requests keep the ordinary forward_early path.
    drafter = (
        graph_drafters.get(action.depth)
        if graph_drafters and action.depth and not active_exits
        else None
    )
    output, measured = meter.run(
        lambda: generate(
            model,
            prompt,
            token_limit,
            action.depth,
            action.length,
            active_exits,
            ("periodic" if observer_period > 1 else "all") if active_exits else "none",
            period=observer_period,
            eos=eos,
            adaptive_drafts=adaptive_drafts,
            graph_drafter=drafter,
            stop_criteria=stop_criteria,
            tokenizer=tokenizer,
        ),
        min_seconds,
    )
    output["greedy_match"] = reference is None or output["tokens"] == reference
    if not output["greedy_match"] and stop_on_mismatch:
        raise AssertionError(
            f"Greedy output mismatch for depth={action.depth}, length={action.length}"
        )
    return output, measured


DYNAMIC_K_FALLBACK_DEPTH = 4


def dynamic_k_depth(frozen_action):
    """Exit depth for dynamic_k: the frozen depth, or the shallowest drafter when the
    frozen baseline is ordinary decoding (as on hardware where no speculative config
    beats it); in-request draft-length adaptation needs a drafter."""
    return frozen_action.depth if frozen_action.depth > 0 else DYNAMIC_K_FALLBACK_DEPTH


def prompt_context(prompt):
    """Coarse prompt type used to specialise the selector: dataset plus length bucket."""
    features = controller_study.extract_permitted_features(prompt, len(prompt["ids"]))
    length = "short" if features.prompt_length_tokens < SHORT_PROMPT_TOKENS else "long"
    return f"{prompt['dataset']}:{length}"


def row(prompt, policy, action, output, measured, split, repeat=0, order=0):
    observations = [o for c in output["cycles"] for o in c["observations"]]
    return {
        "prompt_id": prompt["id"],
        "dataset": prompt["dataset"],
        "split": split,
        "policy": policy,
        "repeat": repeat,
        "order": order,
        "depth": action.depth,
        "draft_length": action.length,
        "observed_exits": action.observations,
        "tokens": output["tokens"],
        "generated_tokens": len(output["tokens"]),
        "prompt_tokens": len(prompt["ids"]),
        "finish_reason": output.get("finish_reason", "length"),
        "latency_s": measured["latency_s"],
        "energy_j": measured["energy_j"],
        "static_idle_energy_j": measured.get("static_idle_energy_j"),
        "dynamic_energy_j": measured.get("dynamic_energy_j"),
        "idle_power_w": measured.get("idle_power_w"),
        "measure_repetitions": measured.get("measure_repetitions", 1),
        "t_start_unix": measured.get("t_start_unix"),
        "t_end_unix": measured.get("t_end_unix"),
        "cpu_energy_j": measured.get("secondary_energy_j"),
        "cpu_energy_boundary": measured.get("secondary_boundary"),
        "gpu_temp_c_start": measured.get("gpu_temp_c_start"),
        "gpu_temp_c_end": measured.get("gpu_temp_c_end"),
        "gpu_clock_mhz": measured.get("gpu_clock_mhz_end"),
        "energy_boundary": measured["boundary"],
        "energy_source": measured["source"],
        "energy_reason": measured["energy_reason"],
        "valid_feedback": sum(o["valid"] for o in observations),
        "excluded_feedback": sum(not o["valid"] for o in observations),
        "observer_probe_cycles": sum(bool(c["observations"]) for c in output["cycles"]),
        "accepted_drafts": sum(c["accepted"] for c in output["cycles"]),
        "drafted_tokens": sum(len(c["draft"]) for c in output["cycles"]),
        "cycles": len(output["cycles"]),
        "greedy_match": output.get("greedy_match", True),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=int, default=4, help="prompts per dataset")
    parser.add_argument("--test", type=int, default=2, help="held-out prompts per dataset")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xpu", "mps"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument(
        "--observer-period",
        type=int,
        default=1,
        help="Project observer heads every M-th verification cycle, starting at cycle 0",
    )
    parser.add_argument(
        "--idle-seconds",
        type=float,
        default=0,
        help="Idle sample duration after model warmup; 0 disables idle subtraction",
    )
    parser.add_argument("--idle-samples", type=int, default=3)
    parser.add_argument(
        "--task-quality",
        action="store_true",
        help="Keep full prompts, decode completions, score GSM8K, and export HumanEval tasks",
    )
    parser.add_argument(
        "--output", type=Path, help="JSON report path (Markdown report uses the same name with .md)"
    )
    parser.add_argument(
        "--energy-source", choices=("auto", "none", "nvml", "rapl", "emi", "file"), default="auto"
    )
    parser.add_argument("--counter-file", help="external cumulative energy counter text file")
    parser.add_argument(
        "--counter-unit", choices=("joules", "millijoules", "microjoules"), default="joules"
    )
    parser.add_argument("--energy-scope", help="required for external file, e.g. whole_device")
    parser.add_argument(
        "--probe", action="store_true", help="check device and energy counter without loading model"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1, help="held-out repeats per prompt")
    parser.add_argument("--objective", choices=("auto", "latency", "energy"), default="auto")
    parser.add_argument(
        "--observer-pairs", type=int, default=3, help="paired base/observed calibration repetitions"
    )
    parser.add_argument(
        "--include-del",
        action="store_true",
        help="Add the independent greedy DEL port; requires --output (depth-12 baseline is always included)",
    )
    parser.add_argument("--del-max-drafts", type=int, default=18)
    parser.add_argument("--del-decay", type=float, default=0.95)
    parser.add_argument(
        "--del-projection-chunk",
        type=int,
        default=32,
        help="Bound DEL shadow LM-head projection positions per chunk",
    )
    # --- Efficiency levers ---
    parser.add_argument(
        "--quantize",
        choices=("int4", "int8"),
        default=None,
        help="bitsandbytes weight quantization (CUDA only). "
        "int4 uses NF4 double-quant (~25%% energy reduction); "
        "int8 uses LLM.int8 (~10-15%%). "
        "Re-verify token matches after enabling.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        dest="compile_model",
        help="torch.compile the model with mode=reduce-overhead "
        "(PyTorch >= 2.0, CUDA recommended, ~5-10%% latency).",
    )
    parser.add_argument(
        "--attn",
        choices=("auto", "sdpa", "eager", "flash_attention_2"),
        default="auto",
        help="Attention backend. 'auto' selects sdpa on CUDA, "
        "eager on CPU/MPS. Re-verify token matches after "
        "switching from eager.",
    )
    parser.add_argument(
        "--adaptive-drafts",
        action="store_true",
        help="Shorten drafts below 50%% recent acceptance and decode "
        "ordinarily below 30%%, with periodic re-probes.",
    )
    parser.add_argument(
        "--selector-priors",
        type=Path,
        default=None,
        help="Development sweep report (baseline_selection output); its per-config cost per "
        "token starts the adaptive selector's arms (exploratory, off by default)",
    )
    parser.add_argument(
        "--selector-prior-weight",
        type=float,
        default=3.0,
        help="Pseudo-samples given to each --selector-priors cost",
    )
    parser.add_argument(
        "--context-selector",
        action="store_true",
        help="Score selector arms per prompt context (dataset and "
        "short/long prompt) once that context has samples.",
    )
    parser.add_argument(
        "--admitted-configs",
        default="",
        help="Comma list such as d4_k3,d8_k2: configurations admitted on the development sweep "
        "under the margin rule (phase0). A held-out mismatch of an admitted configuration is "
        "recorded but does not exclude it from the adaptive controllers, and its feedback is "
        "used, so controllers and the frozen baseline face the same admission rule. Default: "
        "strict (any mismatch excludes).",
    )
    parser.add_argument(
        "--stop-on-mismatch",
        action="store_true",
        help="Abort on the first greedy mismatch (old behaviour). By default "
        "the mismatch is recorded and that configuration is excluded "
        "from the adaptive selector and bandit.",
    )
    parser.add_argument(
        "--cuda-graph-drafts",
        action="store_true",
        help="PROTOTYPE: replay draft steps as CUDA Graphs with a static "
        "KV cache (CUDA only; not with --compile or --quantize).",
    )
    parser.add_argument(
        "--gpu-clock-mhz",
        type=int,
        default=None,
        help="Lock the NVIDIA graphics clock during the run (admin/root).",
    )
    parser.add_argument(
        "--gpu-power-limit-w",
        type=float,
        default=None,
        help="Cap NVIDIA board power during the run (admin/root).",
    )
    parser.add_argument(
        "--min-measure-seconds",
        type=float,
        default=None,
        help="Repeat each deterministic request until this window elapses and report the "
        "per-request mean (NVML updates too coarsely for sub-second requests). "
        "Default: 1.0 with an energy counter, else 0.",
    )
    parser.add_argument(
        "--cpu-energy-source",
        choices=("none", "emi", "rapl"),
        default="none",
        help="Also read a host CPU-package counter (Windows EMI or Linux RAPL) over the "
        "same window as the GPU counter.",
    )
    parser.add_argument(
        "--task-stops",
        action="store_true",
        help="Apply task stop strings (GSM8K 'Question:', HumanEval top-level def/class/"
        "if/print/#) to every decoder via the committed-output contract.",
    )
    parser.add_argument(
        "--published-baselines",
        action="store_true",
        help="Add published-style adaptive baselines: Thompson sampling (EESD), EXP3 "
        "(BanditSpec EXP3Spec) and dynamic_k (in-request draft-length adaptation at the "
        "frozen depth, or depth 4 if the frozen baseline is ordinary decoding). 'bandit' is the UCB baseline (BanditSpec UCBSpec).",
    )
    parser.add_argument(
        "--headroom-arms",
        action="store_true",
        help="Also run every fixed (depth, length) arm on each held-out prompt "
        "(policies arm_dX_kY) so headroom.py can compute the per-prompt oracle.",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=0.0,
        help="Sleep between held-out prompts so GPU temperature returns toward baseline.",
    )
    parser.add_argument(
        "--split-config",
        type=Path,
        default=None,
        help="Path to JSON split configuration or resolved benchmark splits (Phase P0).",
    )
    parser.add_argument(
        "--gsm8k-calib",
        type=int,
        default=None,
        help="Independent GSM8K calibration prompt count.",
    )
    parser.add_argument(
        "--gsm8k-test",
        type=int,
        default=None,
        help="Independent GSM8K test prompt count.",
    )
    parser.add_argument(
        "--humaneval-calib",
        type=int,
        default=None,
        help="Independent HumanEval calibration prompt count.",
    )
    parser.add_argument(
        "--humaneval-test",
        type=int,
        default=None,
        help="Independent HumanEval test prompt count.",
    )
    parser.add_argument(
        "--frozen-baseline",
        type=Path,
        default=None,
        help="Path to serialized frozen baseline JSON from Phase P4 sweep.",
    )
    parser.add_argument(
        "--controller-study",
        action="store_true",
        help="Evaluate equal-information control policies (frozen context, etc.).",
    )
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")
    if not args.probe and not args.output:
        parser.error("The new eight-policy protocol requires an explicit --output path")
    if args.output and (args.output.exists() or args.output.with_suffix(".md").exists()):
        parser.error("Choose unused --output paths to preserve existing results")
    if args.task_quality and args.cuda_graph_drafts:
        parser.error(
            "Full-prompt task-quality evaluation is not supported by the fixed-size CUDA graph cache"
        )
    try:
        del_config = DELConfig(
            max_drafts=args.del_max_drafts,
            decay=args.del_decay,
            projection_chunk=args.del_projection_chunk,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.include_del and not args.output:
        parser.error("--include-del requires --output to preserve the original latest reports")
    if args.include_del and (
        args.quantize or args.compile_model or args.cuda_graph_drafts or args.adaptive_drafts
    ):
        parser.error(
            "DEL baseline comparison requires no --quantize/--compile/--cuda-graph-drafts/--adaptive-drafts"
        )
    if (
        min(
            args.calibration,
            args.test,
            args.tokens,
            args.threads,
            args.observer_pairs,
            args.repeats,
            args.observer_period,
            args.idle_samples,
        )
        < 1
    ):
        parser.error("counts must be positive")
    if not 0 <= args.idle_seconds < float("inf"):
        parser.error("--idle-seconds must be finite and nonnegative")
    if (args.task_quality or args.idle_seconds or args.observer_period != 1) and not args.output:
        parser.error("Publication options require --output to preserve historical reports")
    xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if args.device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("xpu" if xpu_available else ("mps" if mps_available else "cpu"))
        )
    else:
        device = args.device
    if (
        (device == "cuda" and not torch.cuda.is_available())
        or (device == "xpu" and not xpu_available)
        or (device == "mps" and not mps_available)
    ):
        parser.error(f"{device} is unavailable in this PyTorch installation or on this machine")
    try:
        resolve_dtype(args.precision, device)
    except ValueError as error:
        parser.error(str(error))
    if (args.gpu_clock_mhz is not None or args.gpu_power_limit_w is not None) and device != "cuda":
        parser.error("--gpu-clock-mhz and --gpu-power-limit-w require --device cuda")
    if args.cuda_graph_drafts and (device != "cuda" or args.compile_model or args.quantize):
        parser.error("--cuda-graph-drafts requires --device cuda and no --compile/--quantize")
    meter = Meter(
        device, args.energy_source, args.counter_file, args.counter_unit, args.energy_scope
    )
    if args.probe:
        print(json.dumps(meter.describe(), indent=2))
        meter.close()
        return
    if args.objective == "energy" and not meter.available:
        parser.error("Energy requested but no working counter: " + str(meter.reason))
    if args.min_measure_seconds is None:
        args.min_measure_seconds = 1.0 if meter.available else 0.0
    if args.min_measure_seconds < 0 or args.cooldown_seconds < 0:
        parser.error("--min-measure-seconds and --cooldown-seconds must be nonnegative")
    if args.cpu_energy_source != "none":
        meter.secondary = Meter("cpu", args.cpu_energy_source)
        if not meter.secondary.available:
            parser.error("CPU energy counter unavailable: " + str(meter.secondary.reason))
    if args.idle_seconds and not meter.available:
        parser.error("Idle calibration requires an available energy counter")
    objective = (
        ("energy" if meter.available else "latency") if args.objective == "auto" else args.objective
    )
    torch.set_num_threads(args.threads)
    if args.split_config:
        if args.split_config.exists():
            cfg_data = json.loads(args.split_config.read_text(encoding="utf-8"))
            if "manifest" in cfg_data and "calibration_prompts" in cfg_data:
                calibration = cfg_data["calibration_prompts"]
                heldout = cfg_data["test_prompts"]
                dataset_info = cfg_data["manifest"]
            else:
                cfg = protocol.SplitConfig(**cfg_data)
                splits = protocol.load_dataset_splits(cfg)
                calibration = splits["calibration_prompts"]
                heldout = splits["test_prompts"]
                dataset_info = splits["manifest"]
        else:
            parser.error(f"Split config file {args.split_config} not found")
    elif any(
        opt is not None
        for opt in (args.gsm8k_calib, args.gsm8k_test, args.humaneval_calib, args.humaneval_test)
    ):
        cfg = protocol.SplitConfig(
            seed=args.seed,
            gsm8k_calibration=args.gsm8k_calib
            if args.gsm8k_calib is not None
            else args.calibration,
            gsm8k_test=args.gsm8k_test if args.gsm8k_test is not None else args.test,
            humaneval_calibration=args.humaneval_calib
            if args.humaneval_calib is not None
            else args.calibration,
            humaneval_test=args.humaneval_test if args.humaneval_test is not None else args.test,
        )
        splits = protocol.load_dataset_splits(cfg)
        calibration = splits["calibration_prompts"]
        heldout = splits["test_prompts"]
        dataset_info = splits["manifest"]
    else:
        calibration, heldout, dataset_info = load_prompts(args.calibration, args.test, args.seed)
    model, tokenizer, revision = load_model(
        device,
        args.precision,
        quantize=args.quantize,
        attn=args.attn,
        compile_model=args.compile_model,
    )
    eos = (tokenizer.eos_token_id,) if tokenizer.eos_token_id is not None else ()
    for prompt in calibration + heldout:
        if args.task_quality and prompt["dataset"] == "gsm8k":
            prompt["text"] = (
                "Solve the problem. Finish with '#### <numeric answer>'.\n" + prompt["text"]
            )
        prompt["ids"] = tokenizer.encode(prompt["text"], add_special_tokens=True)
        if not args.task_quality:
            prompt["ids"] = prompt["ids"][:MAX_PROMPT_TOKENS]
        prompt["stop"] = (
            task_stop_criteria(prompt["dataset"], eos, args.tokens) if args.task_stops else None
        )
    stop_tokenizer = tokenizer if args.task_stops else None

    def reference_tokens(prompt):
        """Greedy reference under the same stop contract as every candidate decoder."""
        return native_greedy(
            model, prompt["ids"], args.tokens, eos,
            stop_criteria=prompt["stop"], tokenizer=stop_tokenizer,
        )
    priors = None
    if args.selector_priors:
        sweep = json.loads(args.selector_priors.read_text(encoding="utf-8"))
        field = "energy_j_per_token" if objective == "energy" else "latency_s_per_token"
        priors = {}
        for r in sweep.get("sweep_records", []):
            value = r.get(field)
            if value is None and field == "latency_s_per_token" and r.get("requests"):
                tok = sum(q["generated_tokens"] for q in r["requests"])
                value = sum(q["latency_s"] for q in r["requests"]) / tok if tok else None
            if value is not None:
                priors[(r["depth"], r["draft_length"])] = value
    selector = Selector(objective=objective, context_aware=args.context_selector,
                        priors=priors, prior_weight=args.selector_prior_weight if priors else 0.0)
    drafters = (
        build_graph_drafters(
            model, selector.depths, args.tokens, max(arm.length for arm in selector.arms)
        )
        if args.cuda_graph_drafts
        else None
    )
    bandit = CostBandit(selector.arms, objective=objective)
    extra_bandits = (
        {
            "thompson": ThompsonBandit(selector.arms, objective=objective, seed=args.seed),
            "exp3": Exp3Bandit(selector.arms, objective=objective, seed=args.seed),
        }
        if args.published_baselines
        else {}
    )
    # Full sweep grid (not just the selector's arms) so the oracle is a true ceiling.
    headroom_arms = (
        [Action(d, k) for d in (4, 8, 12) for k in (1, 2, 3, 4)] if args.headroom_arms else []
    )
    rows = []
    mismatches = []
    excluded = set()
    admitted = {
        tuple(int(x) for x in c.strip().lstrip("d").split("_k"))
        for c in args.admitted_configs.split(",") if c.strip()
    }

    def usable(result, action):
        """Feedback is valid if exact, or a mismatch of a margin-admitted configuration."""
        return result[0]["greedy_match"] or action.key in admitted

    frozen_action = Action(4, 3)
    frozen_manifest = None
    if args.frozen_baseline:
        if args.frozen_baseline.exists():
            frozen_manifest = baseline_selection.load_frozen_baseline(args.frozen_baseline)
            winner = frozen_manifest["chosen_fixed_action"]
            frozen_action = Action(winner["depth"], winner["draft_length"])
        else:
            parser.error(f"Frozen baseline file {args.frozen_baseline} not found")

    ledger = cost_ledger.CostLedger()

    policy_names = [
        "ordinary",
        "fixed",
        "fixed_d12_k3",
        "never_observe",
        "selected_observe",
        "always_observe",
        "bandit",
        "adaptive",
    ]
    if args.controller_study:
        policy_names.append("frozen_context")
    if args.include_del:
        policy_names += ["del"]
    policy_names += list(extra_bandits)
    if args.published_baselines:
        policy_names.append("dynamic_k")
    policy_names += [f"arm_d{arm.depth}_k{arm.length}" for arm in headroom_arms]

    frozen_context_selector = None
    if args.controller_study:
        frozen_context_selector = controller_study.FrozenContextSelector(
            short_action=frozen_action,
            long_action=Action(8, 3),
            threshold_tokens=SHORT_PROMPT_TOKENS,
        )

    def execute(prompt, policy, action, reference, split, repeat=0, order=0):
        """Run one request, record its row, and exclude a mismatching configuration."""
        t_pre = time.perf_counter()
        if policy == "del":
            result = meter.run(
                lambda: generate_del(
                    model, prompt["ids"], args.tokens, eos, del_config,
                    stop_criteria=prompt["stop"], tokenizer=stop_tokenizer,
                ),
                args.min_measure_seconds,
            )
            result[0]["greedy_match"] = result[0]["tokens"] == reference
            if not result[0]["greedy_match"] and args.stop_on_mismatch:
                raise AssertionError("Greedy output mismatch for DEL")
        else:
            result = run_one(
                model,
                meter,
                prompt["ids"],
                args.tokens,
                action,
                eos,
                reference,
                args.adaptive_drafts or policy == "dynamic_k",
                drafters,
                args.stop_on_mismatch,
                args.observer_period,
                stop_criteria=prompt["stop"],
                tokenizer=stop_tokenizer,
                min_seconds=args.min_measure_seconds,
            )
        t_post = time.perf_counter()
        overhead_s = max(0.0, (t_post - t_pre) - result[1]["latency_s"])
        ledger.record(
            request_index=len(rows),
            prompt_id=prompt["id"],
            policy=policy,
            repeat=repeat,
            generated_tokens=len(result[0]["tokens"]),
            generation_energy_j=result[1].get("energy_j"),
            overhead_energy_j=0.0,
            generation_latency_s=result[1]["latency_s"],
            overhead_latency_s=overhead_s,
            greedy_match=result[0].get("greedy_match", True),
        )
        rows.append(row(prompt, policy, action, *result, split, repeat, order))
        rows[-1]["observer_period"] = args.observer_period
        if args.task_quality and split == "test":
            rows[-1]["completion"] = visible_text(
                result[0]["tokens"], tokenizer, TASK_STOP_STRINGS.get(prompt.get("dataset", ""), ())
            )
            rows[-1]["hit_token_limit"] = result[0].get("finish_reason") == "length" or (
                len(result[0]["tokens"]) >= args.tokens and result[0]["tokens"][-1] not in eos
            )
        if policy == "del":
            rows[-1].update(
                depth=None,
                draft_length=None,
                observed_exits=list(range(1, len(model.model.layers))),
                del_cycles=result[0]["cycles"],
                valid_feedback=sum(c["valid_shadow_predictions"] for c in result[0]["cycles"]),
                excluded_feedback=sum(
                    c["excluded_shadow_predictions"] for c in result[0]["cycles"]
                ),
            )
        if not result[0]["greedy_match"]:
            index = first_divergence(result[0]["tokens"], reference)
            mismatches.append(
                {
                    "prompt_id": prompt["id"],
                    "policy": policy,
                    "split": split,
                    "repeat": repeat,
                    "depth": None if policy == "del" else action.depth,
                    "draft_length": None if policy == "del" else action.length,
                    "token_index": index,
                    "actual": result[0]["tokens"][index : index + 1],
                    "expected": reference[index : index + 1],
                }
            )
            if (policy != "del" and action.key not in excluded and action.key != (0, 0)
                    and action.key not in admitted):
                excluded.add(action.key)
                selector.exclude(action.key)
                bandit.exclude(action.key)
                for extra in extra_bandits.values():
                    extra.exclude(action.key)
                print(
                    f"Greedy mismatch: excluding depth={action.depth}, "
                    f"length={action.length} from adaptive selection",
                    flush=True,
                )
        return result

    print(
        f"Model loaded; objective={objective}; energy boundary={meter.scope or 'unavailable'}",
        flush=True,
    )

    cleanup = ExitStack()
    try:
        gpu_settings = cleanup.enter_context(pinned_gpu(args.gpu_clock_mhz, args.gpu_power_limit_w))
        # Calibrate base actions on the first prompt, then observer overhead
        # with executed same-prompt pairs across distinct calibration prompts.
        first = calibration[0]
        ref = reference_tokens(first)
        if args.idle_seconds:
            meter.calibrate_idle(args.idle_seconds, args.idle_samples)
        for arm in selector.arms:
            result = execute(first, "calibration", arm, ref, "calibration")
            if usable(result, arm):
                selector.update(arm, result[1], result[0], prompt_context(first))
                bandit.update(arm, result[1], result[0])
                for extra in extra_bandits.values():
                    extra.update(arm, result[1], result[0])
        observed_arm = Action(8, 3, (4,))
        all_arm = Action(8, 3, (4, 12))
        pair_prompt_ids = []
        pair_rng = random.Random(args.seed + 2)
        for pair_index in range(args.observer_pairs):
            prompt = calibration[pair_index % len(calibration)]
            pair_prompt_ids.append(prompt["id"])
            reference = (
                ref if prompt is first else reference_tokens(prompt)
            )
            modes = [("selected", observed_arm), ("all", all_arm)]
            pair_rng.shuffle(modes)
            for mode, arm in modes:
                base_arm = Action(arm.depth, arm.length)
                order = ["base", "observed"]
                pair_rng.shuffle(order)
                results = {}
                for position, kind in enumerate(order):
                    chosen = base_arm if kind == "base" else arm
                    results[kind] = execute(
                        prompt,
                        "calibration_pair_" + mode + "_" + kind,
                        chosen,
                        reference,
                        "calibration",
                        pair_index,
                        position,
                    )
                    if results[kind][0]["greedy_match"]:
                        selector.update(
                            chosen, results[kind][1], results[kind][0], prompt_context(prompt)
                        )
                if all(r[0]["greedy_match"] for r in results.values()):
                    selector.record_observer_pair(results["base"], results["observed"], mode)

        # Additional calibration prompts: update the online selector.
        for index, prompt in enumerate(calibration[1:]):
            reference = reference_tokens(prompt)
            action = selector.choose(
                len(calibration) + len(heldout) * args.repeats - index, prompt_context(prompt)
            )
            bandit_action = bandit.choose()
            result = execute(prompt, "adaptive_calibration", action, reference, "calibration")
            if usable(result, action):
                selector.update(action, result[1], result[0], prompt_context(prompt))
            bandit_result = execute(
                prompt, "bandit_calibration", bandit_action, reference, "calibration"
            )
            if usable(bandit_result, bandit_action):
                bandit.update(bandit_action, bandit_result[1], bandit_result[0])
            # Published-style baselines get the same calibration budget as 'bandit'.
            for extra_name, extra in extra_bandits.items():
                extra_action = extra.choose()
                extra_result = execute(
                    prompt, extra_name + "_calibration", extra_action, reference, "calibration"
                )
                if usable(extra_result, extra_action):
                    extra.update(extra_action, extra_result[1], extra_result[0])

        # Test: same prompt/reference for every policy. Online selector may
        # learn from previous test requests, but no parameters are retuned.
        rng = random.Random(args.seed + 1)
        request_index = 0
        total_requests = len(heldout) * args.repeats
        for prompt_index, prompt in enumerate(heldout):
            reference = reference_tokens(prompt)
            for repeat in range(args.repeats):
                adaptive_action = selector.choose(
                    total_requests - request_index, prompt_context(prompt)
                )
                bandit_action = bandit.choose()
                policies = [
                    ("ordinary", Action()),
                    ("fixed", frozen_action),
                    ("fixed_d12_k3", Action(12, 3)),
                    ("never_observe", Action(8, 3)),
                    ("selected_observe", Action(8, 3, (4,))),
                    ("always_observe", Action(8, 3, (4, 12))),
                    ("bandit", bandit_action),
                    ("adaptive", adaptive_action),
                ]
                if args.controller_study and frozen_context_selector:
                    features = controller_study.extract_permitted_features(
                        prompt, len(prompt["ids"])
                    )
                    policies.append(("frozen_context", frozen_context_selector.select(features)))
                if args.include_del:
                    policies.append(("del", Action()))
                for extra_name, extra in extra_bandits.items():
                    policies.append((extra_name, extra.choose()))
                if args.published_baselines:
                    policies.append(("dynamic_k", Action(dynamic_k_depth(frozen_action), 4)))
                for arm in headroom_arms:
                    policies.append((f"arm_d{arm.depth}_k{arm.length}", arm))
                rng.shuffle(policies)
                for order, (name, action) in enumerate(policies):
                    result = execute(prompt, name, action, reference, "test", repeat, order)
                    if name == "del" or not usable(result, action):
                        continue
                    if name == "adaptive":
                        selector.update(action, result[1], result[0], prompt_context(prompt))
                    elif name == "bandit":
                        bandit.update(action, result[1], result[0])
                    elif name in extra_bandits:
                        extra_bandits[name].update(action, result[1], result[0])
                request_index += 1
            print(f"Completed test prompt {prompt_index + 1}/{len(heldout)}", flush=True)
            if args.cooldown_seconds:
                time.sleep(args.cooldown_seconds)
    finally:
        try:
            cleanup.close()
        finally:
            meter.close()

    aggregates = {}
    for name in policy_names:
        group = [r for r in rows if r["policy"] == name and r["split"] == "test"]
        aggregates[name] = {
            "runs": len(group),
            "median_latency_s": statistics.median(r["latency_s"] for r in group),
            "total_latency_s": sum(r["latency_s"] for r in group),
            "total_generated_tokens": sum(r["generated_tokens"] for r in group),
            "latency_s_per_token": (
                sum(r["latency_s"] for r in group) / sum(r["generated_tokens"] for r in group)
            ),
            "energy_j": (
                sum(r["energy_j"] for r in group)
                if all(r["energy_j"] is not None for r in group)
                else None
            ),
            "energy_j_per_token": (
                sum(r["energy_j"] for r in group) / sum(r["generated_tokens"] for r in group)
                if all(r["energy_j"] is not None for r in group)
                else None
            ),
            "all_greedy_match": all(r["greedy_match"] for r in group),
            "greedy_mismatches": sum(not r["greedy_match"] for r in group),
        }
        aggregates[name].update(publication.energy_components(group))
    paired_observer_deltas = []
    paired_vs_ordinary = []
    for prompt in heldout:
        for repeat in range(args.repeats):
            group = {
                r["policy"]: r
                for r in rows
                if r["split"] == "test" and r["prompt_id"] == prompt["id"] and r["repeat"] == repeat
            }
            for mode in ("selected_observe", "always_observe"):
                paired_observer_deltas.append(
                    {
                        "prompt_id": prompt["id"],
                        "repeat": repeat,
                        "mode": mode,
                        "latency_delta_s": group[mode]["latency_s"]
                        - group["never_observe"]["latency_s"],
                        "energy_delta_j": (
                            group[mode]["energy_j"] - group["never_observe"]["energy_j"]
                            if group[mode]["energy_j"] is not None
                            and group["never_observe"]["energy_j"] is not None
                            else None
                        ),
                    }
                )
            for policy in policy_names[1:]:
                paired_vs_ordinary.append(
                    {
                        "prompt_id": prompt["id"],
                        "repeat": repeat,
                        "policy": policy,
                        "latency_delta_s": group[policy]["latency_s"]
                        - group["ordinary"]["latency_s"],
                        "energy_delta_j": (
                            group[policy]["energy_j"] - group["ordinary"]["energy_j"]
                            if group[policy]["energy_j"] is not None
                            and group["ordinary"]["energy_j"] is not None
                            else None
                        ),
                    }
                )
    # Feasibility checks use only executed held-out policies. They are
    # descriptive, not a counterfactual oracle for unexecuted configurations.
    objective_key = "energy_j" if objective == "energy" else "latency_s"
    fixed_candidates = ("ordinary", "fixed", "never_observe", "fixed_d12_k3")
    winner_by_prompt = {}
    for prompt in heldout:
        means = {}
        for policy in fixed_candidates:
            # Only exact-output runs can win; a mismatching setting is not a valid candidate.
            group = [
                r
                for r in rows
                if r["split"] == "test"
                and r["greedy_match"]
                and r["prompt_id"] == prompt["id"]
                and r["policy"] == policy
            ]
            if group:
                means[policy] = statistics.median(
                    r[objective_key] / r["generated_tokens"] for r in group
                )
        if means:
            winner_by_prompt[prompt["id"]] = min(means, key=means.get)
    observation_overhead = {}
    for mode in ("selected_observe", "always_observe"):
        selected = [r for r in paired_observer_deltas if r["mode"] == mode]
        deltas = [
            r["energy_delta_j" if objective == "energy" else "latency_delta_s"] for r in selected
        ]
        observation_overhead[mode] = {
            "mean_delta_per_request": statistics.mean(deltas),
            "median_delta_per_request": statistics.median(deltas),
            "n": len(deltas),
        }
    feasibility = {
        "best_executed_fixed_by_prompt": winner_by_prompt,
        "best_fixed_varies_across_prompts": len(set(winner_by_prompt.values())) > 1,
        "observation_overhead": observation_overhead,
        "warning": "Descriptive short-run comparisons; repeat on more prompts and hardware.",
    }
    calibration_rows = [r for r in rows if r["split"] == "calibration"]
    objective_key = "energy_j" if objective == "energy" else "latency_s"
    report = {
        "schema_version": 2,
        "calibration_runs": len(calibration_rows),
        "observer_pair_prompt_ids": pair_prompt_ids,
        "observer_pair_unique_prompts": len(set(pair_prompt_ids)),
        "calibration_total_objective": sum(r[objective_key] for r in calibration_rows),
        "paired_observer_deltas": paired_observer_deltas,
        "paired_vs_ordinary": paired_vs_ordinary,
        "mismatches": mismatches,
        "excluded_configurations": sorted(list(key) for key in excluded),
        "admitted_configurations": sorted(list(key) for key in admitted),
        "feasibility": feasibility,
        "model": MODEL,
        "revision": revision,
        "precision": args.precision,
        "device": str(model.device),
        "processor": platform.processor(),
        "measurement": meter.describe(),
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "accelerator_name": (
            torch.cuda.get_device_name()
            if device == "cuda"
            else torch.xpu.get_device_name()
            if device == "xpu"
            else torch.mps.get_name()
            if device == "mps" and hasattr(torch.mps, "get_name")
            else None
        ),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "objective": objective,
        "energy_available": meter.available,
        "energy_boundary": meter.scope,
        "energy_limitation": meter.reason,
        "dataset": dataset_info,
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "gpu_pinning": gpu_settings,
        "selector": selector.summary(),
        "bandit": bandit.summary(),
        "published_baselines": {name: b.summary() for name, b in extra_bandits.items()},
        "aggregates": aggregates,
        "rows": rows,
        "interpretation": "Measured implementation check; small samples do not establish energy savings, superiority, or novelty.",
        "limits": [
            "The implementation uses an attributed LayerSkip inference helper in hardware_aware_selective_feedback.",
            "The energy selector adapts per request; the optional DEL port adapts within requests.",
            "Observer overhead uses repeated paired calibration; thermal/order effects remain.",
            "Fixed depth 4 and no-observation depth 8 are separate predetermined baselines.",
            "No optimized serving backend; counter scope may omit other hardware components.",
            "HumanEval supplies prompt diversity; generated code is not executed or scored.",
        ],
    }
    report["publication_break_even"] = publication.comparisons(report)
    report["environment_provenance"] = run_manifest.get_environment_provenance()
    report["cost_ledger_reconciliation"] = ledger.reconcile()
    report["cost_ledger"] = [asdict(e) for e in ledger.entries]
    if frozen_manifest is not None:
        report["frozen_baseline"] = frozen_manifest
    try:
        report["cumulative_trajectories"] = {
            "adaptive_vs_fixed": ledger.compute_cumulative_trajectory("adaptive", "fixed"),
            "adaptive_vs_ordinary": ledger.compute_cumulative_trajectory("adaptive", "ordinary"),
        }
    except Exception as exc:
        report["cumulative_trajectories"] = {"status": "uncomputed", "reason": str(exc)}
    report["observer_sampling"] = {
        "period": args.observer_period,
        "unit": "verification cycle, starting with cycle 0; no LM-head observers on skipped cycles",
        "calibration": "same period used for paired calibration and held-out observation policies",
    }
    if args.task_quality:
        report["quality_tasks"] = [
            {
                "id": p["id"],
                "dataset": p["dataset"],
                "prompt": p["text"],
                **(
                    {"answer": p["answer"]}
                    if p["dataset"] == "gsm8k"
                    else {"test": p["test"], "entry_point": p["entry_point"]}
                ),
            }
            for p in heldout
        ]
        report["task_quality"] = quality.summarize(rows, report["quality_tasks"])
        report["dataset"]["use"] = (
            "full-prompt task quality; GSM8K scored; HumanEval container execution is a separate step"
        )
        report["limits"][-1] = (
            "HumanEval completions saved; pass@1 requires the separate Docker quality evaluator."
        )
    if args.include_del:
        report["del_baseline"] = {
            "implementation": "independent_greedy_paper_port",
            "paper": "https://arxiv.org/abs/2504.05598v2",
            "upstream_controller_blob": "8c3a3c02968e963ad3ca91fa72ade726b6cc55b5",
            "config": vars(del_config),
            "depths": list(range(1, len(model.model.layers))),
            "state_reset": "per request, initialized from last 32 prompt positions",
            "notes": "See DEL_BASELINE.md; not upstream runtime parity or a reproduction of published speedups.",
            "measurement": "DEL decisions and shadows included; adaptive request selection/update outside Meter, calibration separate.",
        }
        report["del_comparisons"] = {
            baseline: compare_policies(rows, "adaptive", baseline)
            for baseline in ("del", "fixed_d12_k3")
        }
        report["source_sha256"] = {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in (
                "run.py",
                "engine.py",
                "selector.py",
                "del_policy.py",
                "del_comparison.py",
                "vendor/self_speculation/llama_model_utils.py",
            )
        }
    output_file = (
        args.output
        if args.output is not None
        else ROOT / "hardware_aware_selective_feedback" / "results" / "latest.json"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# LayerSkip selective-feedback experiment",
        "",
        f"Model: {MODEL} at {revision}; {args.precision} on {model.device}.",
        f"Objective: {objective}. Energy boundary: {report['energy_boundary'] or 'unavailable'}.",
        f"Counter: {meter.source or meter.reason}.",
        f"Observer pairs: {len(pair_prompt_ids)} across {len(set(pair_prompt_ids))} calibration prompts.",
        f"Best executed fixed setting varies across prompts: {feasibility['best_fixed_varies_across_prompts']}.",
        f"Prompts: {len(calibration)} calibration, {len(heldout)} held out; "
        f"{args.repeats} held-out repeat(s), {args.tokens} maximum generated tokens.",
        (
            f"All {len(rows)} executed requests matched native greedy token IDs."
            if not mismatches
            else f"{len(rows) - len(mismatches)}/{len(rows)} executed requests matched native greedy "
            f"token IDs. Excluded from adaptive/bandit selection after a mismatch: "
            + ", ".join(f"depth={d} length={k}" for d, k in sorted(excluded))
            + ". "
            "Policies with mismatches are not valid exact-output comparisons."
        ),
        "",
        f"Observer projection period: {args.observer_period} verification cycle(s).",
        "",
        "| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in aggregates.items():
        energy = (
            f"{result['energy_j_per_token']:.6f}"
            if result["energy_j_per_token"] is not None
            else "unavailable"
        )
        components = [
            f"{result[key]:.6f}" if result[key] is not None else "not measured"
            for key in ("static_idle_energy_j_per_token", "dynamic_energy_j_per_token")
        ]
        lines.append(
            f"| {name} | {result['runs']} | {result['latency_s_per_token']:.6f} | {energy} "
            f"| {components[0]} | {components[1]} | {result['greedy_mismatches']} |"
        )
    lines += [
        "",
        "Observed feedback cost per request (selected/all): "
        + ", ".join(
            f"{name} {value['median_delta_per_request']:.6f} "
            + ("J" if objective == "energy" else "s")
            for name, value in observation_overhead.items()
        )
        + ".",
        "Observer overhead is measured by same-prompt paired executions. "
        f"Raw runs, order, token IDs, valid feedback, and paired deltas are in {output_file.name}.",
        "Calibration work is reported separately and is not allocated to any single baseline.",
        "This is a correctness and feasibility run. Small samples and hardware measurement variability "
        "do not establish a speed or energy advantage, and there is no novelty claim.",
    ]
    lines += [
        "",
        "Idle subtraction is a resident-model reference estimate, not a physical power decomposition.",
        "Negative dynamic excess values are retained. Selection still optimizes total measured energy.",
    ]
    lines += publication.markdown(report["publication_break_even"])
    if args.task_quality:
        lines += quality.markdown(report["task_quality"])
    if args.include_del:
        lines += comparison_markdown(report["del_comparisons"])
    output_file.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "result": str(output_file),
                "runs": len(rows),
                "objective": objective,
                "greedy_matches": sum(r["greedy_match"] for r in rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
