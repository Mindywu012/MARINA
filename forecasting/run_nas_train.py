import argparse
import copy
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import openai

from exp.exp_multitask import Exp_Multitask

# Make MARINA-V2 root importable when running this file directly.
FILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FILE_DIR if (FILE_DIR / "exp").exists() else FILE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SEARCH_SPACE = {
    "layer_num_1": [0, 1, 2, 3, 4, 5],
    "layer_num_2": [0, 1, 2, 3, 4, 5],
    "d_model": [64, 128, 256, 512, 768, 1024],
    "d_model2": [64, 128, 256, 512, 768, 1024],
    "d_model3": [64, 128, 256, 512, 768, 1024],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "kernel_size": [3, 5, 7, 9, 21, 23, 25],
    "kernel_size_1": [3, 5, 7, 9, 21, 23, 25]
}

SEARCH_KEYS = list(SEARCH_SPACE.keys())


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MARINA NAS training runner (train-focused)")

    # Task
    parser.add_argument("--task_name", type=str, default="multi_task")
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--model", type=str, default="Marina")

    # Data
    parser.add_argument("--data", type=str, default="SST_Multitask_daily")
    parser.add_argument("--root_path", type=str, default="datasets/daily/Agincourt_Reef_Number_v3/train")
    parser.add_argument("--data_path", type=str, default="train.csv")
    parser.add_argument("--freq", type=str, default="d")
    parser.add_argument("--station", type=str, default="ARN")
    parser.add_argument("--features", type=str, default="MS")
    parser.add_argument("--target", type=str, default="WaterTemperature")

    # Core model/training args
    parser.add_argument("--model_id", type=str, default="weather_daily_720")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--enc_in", type=int, default=5)
    parser.add_argument("--factor_num", type=int, default=21)
    parser.add_argument("--c_out", type=int, default=5)
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--individual", action="store_true", default=False)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--label_len", type=int, default=0)
    parser.add_argument("--pred_len", type=int, default=7)
    parser.add_argument("--feature_num", type=int, default=5)
    parser.add_argument("--inverse", type=int, default=1)
    parser.add_argument("--class_num", type=int, default=2)

    # NAS arch args (set every trial)
    parser.add_argument("--kernel_size", type=int, default=25)
    parser.add_argument("--kernel_size_1", type=int, default=3)
    parser.add_argument("--kernel_size_2", type=int, default=3)
    parser.add_argument("--layer_num_1", type=int, default=0)
    parser.add_argument("--layer_num_2", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_model2", type=int, default=256)
    parser.add_argument("--d_model3", type=int, default=256)
    parser.add_argument("--head_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.5)

    # Factor / former args used by model code
    parser.add_argument("--use_factors", type=int, default=1)
    parser.add_argument("--n_components", type=int, default=0)
    parser.add_argument("--embed_type", type=int, default=0)
    parser.add_argument("--dec_in", type=int, default=5)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--d_layers", type=int, default=1)
    parser.add_argument("--nhead", type=int, default=5)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--moving_avg", type=int, default=25)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--distil", action="store_false", default=True)
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--output_attention", action="store_true")
    parser.add_argument("--do_predict", action="store_true")

    # Optimization
    parser.add_argument("--mask_rate", type=float, default=0.25)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--itr", type=int, default=1)
    parser.add_argument("--train_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=0.005)
    parser.add_argument("--des", type=str, default="nas_train")
    parser.add_argument("--loss", type=str, default="MAE")
    parser.add_argument("--lradj", type=str, default="type1")
    parser.add_argument("--use_amp", action="store_true", default=False)

    # Runtime
    parser.add_argument("--use_gpu", type=bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true", default=False)
    parser.add_argument("--devices", type=str, default="0,1,2,3")
    parser.add_argument("--p_hidden_dims", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--p_hidden_layers", type=int, default=2)
    parser.add_argument("--fix_seed", type=int, default=2021)
    parser.add_argument("--use_uv", type=int, default=0)
    parser.add_argument("--few_time_ratio", type=float, default=1.0)
    parser.add_argument("--mode_embed_dim", type=int, default=64)

    # NAS controller
    parser.add_argument("--nas_trials", type=int, default=10, help="number of NAS trials")
    parser.add_argument(
        "--search_strategy",
        type=str,
        default="llm",
        choices=["llm"],
        help="architecture search strategy",
    )
    parser.add_argument("--nas_save_dir", type=str, default="nas/MARINA-V2")

    # LLM search settings
    parser.add_argument("--llm_model", type=str, default="gpt-4-1106-preview")
    parser.add_argument("--llm_temperature", type=float, default=0.5)
    parser.add_argument("--openai_api_key", type=str, default="")
    parser.add_argument("--history_dir", type=str, default="history")

    return parser


def build_setting(args: argparse.Namespace, trial_idx: int) -> str:
    return (
        f"nasv2_{args.task_name}_{args.model_id}_{args.model}_{args.data}_"
        f"sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}_drop{args.dropout}_"
        f"lr{args.learning_rate}_usefactors_{args.use_factors}_fatcornum_{args.factor_num}_"
        f"kernel_size_{args.kernel_size}_{trial_idx}"
    )


def apply_architecture(args: argparse.Namespace, arch: dict) -> None:
    args.layer_num_1 = arch["layer_num_1"]
    args.layer_num_2 = arch["layer_num_2"]
    args.d_model = arch["d_model"]
    args.d_model2 = arch["d_model2"]
    args.d_model3 = arch["d_model3"]
    args.dropout = arch["dropout"]
    args.kernel_size = arch["kernel_size"]
    args.kernel_size_1 = arch["kernel_size"]
    args.kernel_size_2 = arch["kernel_size"]

    dim_size = [args.d_model, args.d_model2, args.d_model3, args.d_model3, args.d_model3, args.d_model3]
    args.head_dim = dim_size[args.layer_num_1] + dim_size[args.layer_num_2]


def save_results(results: list, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    json_path = save_dir / "nas_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    csv_path = save_dir / "nas_results.csv"
    if results:
        fieldnames = list(results[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
    stripped = re.sub(r"```$", "", stripped).strip()
    return stripped


def parse_operation_ids(content: str) -> list:
    cleaned = strip_code_fences(content)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[[^\]]+\]", cleaned, flags=re.S)
        if not match:
            raise ValueError(f"LLM response is not a valid JSON array: {content}")
        data = json.loads(match.group(0))

    if not isinstance(data, list) or len(data) != len(SEARCH_KEYS):
        raise ValueError(f"Expected {len(SEARCH_KEYS)} operation ids, got: {data}")

    op_ids = [int(x) for x in data]

    for i, key in enumerate(SEARCH_KEYS):
        max_idx = len(SEARCH_SPACE[key]) - 1
        if op_ids[i] < 0 or op_ids[i] > max_idx:
            raise ValueError(f"Operation id out of range for {key}: {op_ids[i]} (max {max_idx})")

    return op_ids


def operation_ids_to_arch(op_ids: list) -> dict:
    return {key: SEARCH_SPACE[key][op_ids[i]] for i, key in enumerate(SEARCH_KEYS)}


def build_experiments_prompt(results: list) -> str:
    arch_list = [r["operation_ids"] for r in results]
    mse_list = [r["mse"] for r in results]
    mae_list = [r["mae"] for r in results]
    return """Here are some experimental results that you can use as a reference:
    {}
    Please suggest another parameter list that can improve the model's performance on SST (sea surface temperature) and MHW (marine heatwave) dataset beyond the experimental results provided above.
    You can provide more architecture options.
    """.format(
        "".join(
            [
                "{} gives a MSE of {:.2f}, a MAE of {:.2f}\n".format(arch, mse, mae)
                for arch, mse, mae in zip(arch_list, mse_list, mae_list)
            ]
        )
    )


def load_search_prompt_text() -> str:
    # Current layout: run_nas_train.py under MARINA-V2, prompt file under MARINA-V2/prompt.
    prompt_path = FILE_DIR / "prompt" / "search_prompt.json"
    if not prompt_path.exists():
        prompt_path = PROJECT_ROOT / "prompt" / "search_prompt.json"
    with open(prompt_path, "r", encoding="utf-8") as f:
        search_prompt = json.load(f)
    return json.dumps(search_prompt, indent=2)


def query_llm_for_operation_ids(messages: list, args: argparse.Namespace) -> tuple[list, dict]:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("openai package is required for --search_strategy llm") from e

    api_key = args.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OpenAI API key. Set --openai_api_key or OPENAI_API_KEY")

    client = OpenAI(api_key=api_key)
    completion = client.chat.completions.create(
        model=args.llm_model,
        messages=messages,
        temperature=args.llm_temperature,
    )

    message = completion.choices[0].message
    content = message.content or ""
    op_ids = parse_operation_ids(content)

    assistant_message = {"role": "assistant", "content": content}
    return op_ids, assistant_message


def run_trial(args: argparse.Namespace, trial_idx: int, arch: dict) -> dict:
    trial_args = copy.deepcopy(args)
    apply_architecture(trial_args, arch)

    setting = build_setting(trial_args, trial_idx)

    print("=" * 90)
    print(f"[Trial {trial_idx}] arch={arch}")
    print(f"Setting: {setting}")

    exp = Exp_Multitask(trial_args)
    exp.train(setting)
    mse, mae = exp.test(setting)

    torch.cuda.empty_cache()

    return {
        "trial": trial_idx,
        "setting": setting,
        "mse": float(mse),
        "mae": float(mae),
        **arch,
        "head_dim": int(trial_args.head_dim),
    }


def run_llm_search(args: argparse.Namespace) -> list:
    system_content = "You are an expert in the field of neural architecture search."
    user_input = load_search_prompt_text()
    print(user_input)
    freq_map = {"h": "hourly", "d": "daily", "w": "weekly"}
    freq_name = freq_map.get(args.freq, args.freq)
    suffix = (
        "current dataset is {} datasets, please select parameters accounting for time series "
        "characteristic. Please do not include anything other than the operation ID list in your response."
    ).format(freq_name)

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_input + suffix},
    ]

    results = []
    message_history = []
    performance_history = []

    history_dir = PROJECT_ROOT / args.history_dir
    history_dir.mkdir(parents=True, exist_ok=True)

    for trial_idx in range(1, args.nas_trials + 1):
        op_ids, assistant_message = query_llm_for_operation_ids(messages, args)
        arch = operation_ids_to_arch(op_ids)

        messages.append(assistant_message)
        message_history.append(copy.deepcopy(messages))

        trial_result = run_trial(args, trial_idx, arch)
        trial_result["operation_ids"] = op_ids
        results.append(trial_result)

        rank = sorted([r["mse"] for r in results]).index(trial_result["mse"]) + 1
        trial_result["rank"] = rank

        operation_id_list_str = "".join(str(opid) for opid in op_ids)
        performance_history.append(
            {
                "arch": operation_id_list_str,
                "rank": str(rank),
                "mse": str(trial_result["mse"]),
                "mae": str(trial_result["mae"]),
            }
        )

        print(
            f"[LLM Trial {trial_idx}] ops={op_ids}, mse={trial_result['mse']:.6f}, "
            f"mae={trial_result['mae']:.6f}, rank={rank}"
        )

        next_user_prompt = user_input + build_experiments_prompt(results) + suffix
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": next_user_prompt},
        ]

        with open(history_dir / f"nas_marina_{args.freq}.json", "w", encoding="utf-8") as f:
            json.dump(message_history, f, indent=2, ensure_ascii=False)

        with open(history_dir / f"nas_marina_performance_{args.freq}.json", "w", encoding="utf-8") as f:
            json.dump(performance_history, f, indent=2, ensure_ascii=False)

    return results


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.task_name != "multi_task":
        raise ValueError("This NAS runner only supports --task_name multi_task")

    if args.is_training != 1:
        raise ValueError("Please set --is_training 1 for NAS training")

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        device_ids = args.devices.split(",")
        args.device_ids = [int(i) for i in device_ids]
        args.gpu = args.device_ids[0]

    set_seed(args.fix_seed)

    print(f"[NAS] Strategy=llm, trials={args.nas_trials}, llm_model={args.llm_model}")
    results = run_llm_search(args)

    save_dir = PROJECT_ROOT / args.nas_save_dir
    save_results(results, save_dir)

    best = min(results, key=lambda r: (r["mse"], r["mae"])) if results else None

    print("=" * 90)
    print(f"[NAS Done] Results saved to: {save_dir}")

    if best:
        print(f"[Best] trial={best['trial']}, mse={best['mse']:.6f}, mae={best['mae']:.6f}")
        print(f"[Best Arch] {json.dumps({k: best[k] for k in SEARCH_KEYS}, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
