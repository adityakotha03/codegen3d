import argparse
import base64
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()

IMG_COLS = [f"img-{i}" for i in range(1, 7)]

SYSTEM_PROMPT = """You are an expert AI judge tasked with evaluating images based on how well they follow a given text description. You will be shown two images and need to determine which one better represents the provided description and is more visually appealing.

Your task is to:
1. Analyze how faithfully each image follows the text prompt
2. Consider the visual appeal and quality of each image
3. Choose the better image overall

You MUST respond with only a single number:
- Respond with "1" if the first image is better
- Respond with "2" if the second image is better

Do not provide any explanation, just the number."""


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _require_img_columns(df: pd.DataFrame, path: str) -> None:
    missing = [c for c in ["id", *IMG_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing} (need id and img-1..img-6).")


def build_pairs(
    descriptions_csv: str,
    clip_gt_csv: str,
    clip_gen_csv: str,
    ground_truth_dir: str,
    generated_dir: str,
) -> pd.DataFrame:
    desc = pd.read_csv(descriptions_csv)[["id", "description"]].drop_duplicates(subset=["id"])
    df_gt = pd.read_csv(clip_gt_csv)
    _require_img_columns(df_gt, clip_gt_csv)
    df_gt = df_gt[["id", *IMG_COLS]]
    df_gen = pd.read_csv(clip_gen_csv)
    _require_img_columns(df_gen, clip_gen_csv)
    df_gen = df_gen[["id", *IMG_COLS]]
    merged_clip = pd.merge(df_gt, df_gen, on="id", suffixes=("_gt", "_gen"))
    merged = pd.merge(desc, merged_clip, on="id")
    merged = merged.dropna()
    gt_img_cols = [f"{c}_gt" for c in IMG_COLS]
    gen_img_cols = [f"{c}_gen" for c in IMG_COLS]
    merged["original_file"] = merged[gt_img_cols].idxmax(axis=1).str.replace("_gt", "", regex=False)
    merged["generated_file"] = merged[gen_img_cols].idxmax(axis=1).str.replace("_gen", "", regex=False)

    def view_suffix(img_name: str) -> str:
        return img_name.split("-")[1]

    gt_root = Path(ground_truth_dir)
    gen_root = Path(generated_dir)
    merged["original_file_path"] = merged.apply(
        lambda r: str(gt_root / str(r["id"]) / f"{r['id']}_{view_suffix(r['original_file'])}.png"),
        axis=1,
    )
    merged["generated_file_path"] = merged.apply(
        lambda r: str(gen_root / str(r["id"]) / f"{r['id']}_{view_suffix(r['generated_file'])}.png"),
        axis=1,
    )
    return merged.reset_index(drop=True)


def judge_one(client: OpenAI, model: str, original_path: str, generated_path: str, description: str) -> int:
    original_b64 = encode_image(original_path)
    generated_b64 = encode_image(generated_path)
    user_text = (
        f"Description: {description}\n\n"
        "Please judge which image better follows this description and is more appealing. "
        "First image vs Second image."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{original_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{generated_b64}"}},
                ],
            },
        ],
        max_tokens=10,
        temperature=0,
    )
    result = (response.choices[0].message.content or "").strip()
    if result in ("1", "2"):
        return int(result)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-4o pairwise image judge (ground truth vs generated).")
    parser.add_argument("--descriptions", default="merged_descriptions.csv", help="CSV with id, description.")
    parser.add_argument("--ground-truth-dir", default="ground_truth", help="Folder of reference renders (id/id_N.png).")
    parser.add_argument(
        "--generated-dir",
        default="llm",
        help="Folder of model renders; should match main.py --output-dir.",
    )
    parser.add_argument(
        "--clip-gt",
        default="merged_descriptions.csv",
        help="Ground-truth CLIP columns (id, img-1..img-6); same as the benchmark merged_descriptions file.",
    )
    parser.add_argument(
        "--clip-gen",
        required=True,
        help="CLIP results CSV for the generated renders (path depends on your --output-dir from main.py).",
    )
    parser.add_argument("--output", default="gpt4o_judgment.csv", help="Output CSV path.")
    parser.add_argument("--judge-model", default="gpt-4o", help="OpenAI vision model id.")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds between API calls.")
    parser.add_argument("--progress-every", type=int, default=10, help="Save partial results every N rows (0 to disable).")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    df = build_pairs(
        args.descriptions,
        args.clip_gt,
        args.clip_gen,
        args.ground_truth_dir,
        args.generated_dir,
    )
    df["gpt4o_judgment"] = pd.NA

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    n = len(df)
    for idx in range(n):
        row = df.iloc[idx]
        o_path, g_path = row["original_file_path"], row["generated_file_path"]
        for path in (o_path, g_path):
            if not Path(path).is_file():
                print(f"missing image: {path}", file=sys.stderr)
        try:
            df.at[idx, "gpt4o_judgment"] = judge_one(
                client,
                args.judge_model,
                o_path,
                g_path,
                row["description"],
            )
        except Exception as e:
            print(f"id {row['id']}: {e}", file=sys.stderr)
            df.at[idx, "gpt4o_judgment"] = 1
        time.sleep(args.sleep)
        if args.progress_every and (idx + 1) % args.progress_every == 0:
            df.to_csv(args.output, index=False)

    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
