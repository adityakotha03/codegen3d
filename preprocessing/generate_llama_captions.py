"""Generate captions for 3D model renders using Llama 3.2 90B Vision (FP8).

This script processes directories of rendered PNG views (produced by the
ground-truth rendering step) and generates a one-sentence description for
each object using all available views.

Requirements:
    pip install vllm Pillow

Usage:
    python generate_llama_captions.py --models-dir 3d_bench
    python generate_llama_captions.py --models-dir 3d_bench --gpus 0,1,2 --tp 3
"""

import argparse
import glob
import json
import logging
import os
import time
from datetime import datetime

from PIL import Image
from vllm import LLM, SamplingParams

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("llama_processing.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def clean_description(description: str) -> str:
    """Post-process description to remove prefix and cut at first period."""
    description = description.strip()

    for prefix in ("the object is a ", "the object is an "):
        if description.lower().startswith(prefix):
            description = description[len(prefix):]
            break

    dot_index = description.find(".")
    if dot_index != -1:
        description = description[:dot_index]

    return description.strip()


def generate_model_description(llm: LLM, sampling_params: SamplingParams, image_paths: list[str]) -> str:
    """Generate a description for a 3D model based on multiple rendered views."""
    logger.info(f"Generating description from {len(image_paths)} images")

    images = []
    for i, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")
        images.append(image)
        logger.info(f"  Loaded image {i + 1}/{len(image_paths)}: {image_path}")

    image_tags = "<|image|>" * len(images)
    question = (
        f"You are shown {len(image_paths)} images depicting different angles of the "
        "same 3D object. Based on all angles, complete this sentence: 'The object is a' "
        "followed by a clear and concise description. Focus on identifying the type of "
        "object and its most notable visual and structural features (e.g., shape, material, "
        "purpose). Examples: 'The object is a wooden box with a lid, resembling a planter "
        "or chest' or 'The object is a low-poly green apple with a smooth surface' or "
        "'The object is a metallic robot figure with articulated joints'. Your response "
        "must start with 'The object is a' and be exactly one sentence."
    )
    prompt = f"{image_tags}<|begin_of_text|>{question}"

    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"image": images},
    }

    start = time.time()
    outputs = llm.generate(inputs, sampling_params)
    elapsed = time.time() - start
    logger.info(f"  Generation took {elapsed:.2f}s")

    raw = outputs[0].outputs[0].text
    logger.info(f"  Raw: {raw}")

    cleaned = clean_description(raw)
    logger.info(f"  Cleaned: {cleaned}")

    return cleaned


def process_models_directory(llm: LLM, sampling_params: SamplingParams, models_dir: str) -> dict:
    """Process all model subdirectories and generate descriptions."""
    descriptions = {}

    model_dirs = sorted(
        d for d in glob.glob(os.path.join(models_dir, "*")) if os.path.isdir(d)
    )
    logger.info(f"Found {len(model_dirs)} model directories in {models_dir}")

    for i, model_dir in enumerate(model_dirs):
        model_id = os.path.basename(model_dir)
        logger.info(f"[{i + 1}/{len(model_dirs)}] Processing {model_id}")

        try:
            png_files = sorted(glob.glob(os.path.join(model_dir, "*.png")))
            if not png_files:
                logger.warning(f"  No PNG images found — skipping")
                descriptions[model_id] = {"description": "No images found", "num_images": 0}
                continue

            start = time.time()
            description = generate_model_description(llm, sampling_params, png_files)
            elapsed = time.time() - start

            descriptions[model_id] = {
                "image_paths": png_files,
                "num_images": len(png_files),
                "description": description,
                "processing_time": elapsed,
            }
            logger.info(f"  Done in {elapsed:.2f}s")

        except Exception as e:
            logger.error(f"  Error: {e}", exc_info=True)
            descriptions[model_id] = {
                "description": f"Error: {e}",
                "num_images": 0,
                "processing_time": 0,
            }

        # Save progress after each model
        progress_path = f"model_descriptions_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(progress_path, "w") as f:
            json.dump(descriptions, f, indent=2)

    return descriptions


def main():
    parser = argparse.ArgumentParser(
        description="Generate captions for 3D model renders using Llama 3.2 90B Vision."
    )
    parser.add_argument(
        "--models-dir", default="3d_bench",
        help="Directory containing per-model subdirectories with rendered PNGs.",
    )
    parser.add_argument(
        "--output", default="model_descriptions.json",
        help="Path to write the final descriptions JSON.",
    )
    parser.add_argument(
        "--model-name", default="neuralmagic/Llama-3.2-90B-Vision-Instruct-FP8-dynamic",
        help="HuggingFace model identifier.",
    )
    parser.add_argument(
        "--gpus", default=None,
        help="Comma-separated GPU IDs (e.g. '0,1,2,3'). Defaults to all visible GPUs.",
    )
    parser.add_argument(
        "--tp", type=int, default=4,
        help="Tensor parallel size (should match number of GPUs).",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=40)
    args = parser.parse_args()

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    logger.info(f"Initializing {args.model_name} with tp={args.tp} ...")
    llm = LLM(
        model=args.model_name,
        max_num_seqs=1,
        enforce_eager=True,
        tensor_parallel_size=args.tp,
        max_model_len=16384,
        gpu_memory_utilization=0.95,
        limit_mm_per_prompt={"image": 8},
    )
    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    script_start = time.time()
    descriptions = process_models_directory(llm, sampling_params, args.models_dir)
    script_time = time.time() - script_start

    with open(args.output, "w") as f:
        json.dump(descriptions, f, indent=2)

    total = len(descriptions)
    successful = sum(1 for d in descriptions.values() if not d["description"].startswith("Error:"))
    logger.info(f"Done in {script_time:.2f}s — {successful}/{total} successful")


if __name__ == "__main__":
    main()
