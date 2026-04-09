"""Generate captions using the smaller Llama 3.2 11B Vision model (quantized).

This variant attempts multi-image inference first (passing all 6 views at once)
and falls back to single-image-per-view with a text-only synthesis step if the
multi-image approach fails.

Requirements:
    pip install vllm transformers Pillow

Usage:
    python generate_llama_captions_multi.py --models-dir 3d_bench
    python generate_llama_captions_multi.py --models-dir 3d_bench --max-images 4
"""

import argparse
import glob
import json
import logging
import os
import time
from datetime import datetime

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("llama_multi_processing.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


def _try_multi_image(
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    image_paths: list[str],
    max_images: int,
) -> tuple[str | None, float]:
    """Try generating a description from multiple images at once."""
    logger.info(f"Attempting multi-image inference with {len(image_paths)} images")

    if len(image_paths) > max_images:
        logger.warning(f"Limiting to first {max_images} images (found {len(image_paths)})")
        image_paths = image_paths[:max_images]

    try:
        images = [Image.open(p).convert("RGB") for p in image_paths]

        question = (
            f"You are shown {len(image_paths)} images depicting different angles of the "
            "same 3D object. Based on all angles, write one clear and concise sentence "
            "describing the object. Focus on identifying the type of object and its most "
            "notable visual and structural features (e.g., shape, material, purpose). "
            "Avoid vague language. Examples: `a wooden box with a lid, resembling a "
            "planter or chest` or `a low-poly green apple.` Be descriptive yet brief "
            "-- your response must be exactly one sentence."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image"} for _ in images],
                    {"type": "text", "text": question},
                ],
            },
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        inputs = {"prompt": prompt, "multi_modal_data": {"image": images}}

        start = time.time()
        outputs = llm.generate(inputs, sampling_params)
        elapsed = time.time() - start

        description = outputs[0].outputs[0].text
        logger.info(f"  Multi-image generation took {elapsed:.2f}s")
        return description, elapsed

    except Exception as e:
        logger.error(f"  Multi-image failed: {e}", exc_info=True)
        return None, 0


def _describe_single_view(
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    image_path: str,
    view_number: int,
    total_views: int,
) -> tuple[str, float]:
    """Generate a description for a single view."""
    image = Image.open(image_path).convert("RGB")

    question = (
        f"This is view {view_number} of {total_views} of a 3D model. "
        "Describe what you see in this specific angle/view of the object. "
        "Focus on the visible features, shape details, and characteristics "
        "from this perspective."
    )

    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = {"prompt": prompt, "multi_modal_data": {"image": image}}

    start = time.time()
    outputs = llm.generate(inputs, sampling_params)
    elapsed = time.time() - start

    return outputs[0].outputs[0].text, elapsed


def _combine_view_descriptions(
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    view_descriptions: list[str],
) -> str:
    """Synthesize individual view descriptions into one comprehensive description."""
    combined = "\n\n".join(f"View {i + 1}: {d}" for i, d in enumerate(view_descriptions))

    question = (
        f"Based on these {len(view_descriptions)} different views of the same 3D object, "
        "provide a comprehensive description of this 3D model. What is the object? "
        "What are its overall shape, key features, and characteristics? Synthesize the "
        f"information from all views to give a complete picture:\n\n{combined}"
    )

    messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = {"prompt": prompt, "multi_modal_data": {}}

    outputs = llm.generate(inputs, sampling_params)
    return outputs[0].outputs[0].text


def generate_model_description(
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    image_paths: list[str],
    max_images: int,
) -> dict:
    """Generate a description — tries multi-image first, falls back to per-view."""
    description, elapsed = _try_multi_image(llm, processor, sampling_params, image_paths, max_images)
    if description is not None:
        return {
            "approach": "multi_image",
            "description": description,
            "individual_views": [],
            "total_generation_time": elapsed,
        }

    logger.info("Falling back to single-image approach")
    view_descriptions = []
    total_time = 0
    for i, path in enumerate(image_paths):
        desc, t = _describe_single_view(llm, processor, sampling_params, path, i + 1, len(image_paths))
        view_descriptions.append(desc)
        total_time += t

    combined = _combine_view_descriptions(llm, processor, sampling_params, view_descriptions)
    return {
        "approach": "single_image_fallback",
        "description": combined,
        "individual_views": view_descriptions,
        "total_generation_time": total_time,
    }


def process_models_directory(
    llm: LLM,
    processor: AutoProcessor,
    sampling_params: SamplingParams,
    models_dir: str,
    max_images: int,
) -> dict:
    """Process all model subdirectories."""
    descriptions = {}
    multi_ok = fallback_used = 0

    model_dirs = sorted(d for d in glob.glob(os.path.join(models_dir, "*")) if os.path.isdir(d))
    logger.info(f"Found {len(model_dirs)} model directories in {models_dir}")

    for i, model_dir in enumerate(model_dirs):
        model_id = os.path.basename(model_dir)
        logger.info(f"[{i + 1}/{len(model_dirs)}] Processing {model_id}")

        try:
            png_files = sorted(glob.glob(os.path.join(model_dir, "*.png")))
            if not png_files:
                logger.warning("  No PNG images found — skipping")
                descriptions[model_id] = {"description": "No images found", "num_images": 0}
                continue

            start = time.time()
            result = generate_model_description(llm, processor, sampling_params, png_files, max_images)
            elapsed = time.time() - start

            if result["approach"] == "multi_image":
                multi_ok += 1
            else:
                fallback_used += 1

            descriptions[model_id] = {
                "image_paths": png_files,
                "num_images": len(png_files),
                "approach_used": result["approach"],
                "description": result["description"],
                "individual_views": result["individual_views"],
                "processing_time": elapsed,
                "generation_time": result["total_generation_time"],
            }
            logger.info(f"  Done ({result['approach']}) in {elapsed:.2f}s")

        except Exception as e:
            logger.error(f"  Error: {e}", exc_info=True)
            descriptions[model_id] = {
                "description": f"Error: {e}",
                "num_images": 0,
                "approach_used": "error",
            }

        # Save progress
        progress_path = f"llama_multi_progress_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(progress_path, "w") as f:
            json.dump(descriptions, f, indent=2)

    total = multi_ok + fallback_used
    if total > 0:
        logger.info(f"Multi-image success: {multi_ok}/{total} ({100 * multi_ok / total:.1f}%)")
        logger.info(f"Fallback used: {fallback_used}/{total} ({100 * fallback_used / total:.1f}%)")

    return descriptions


def main():
    parser = argparse.ArgumentParser(
        description="Generate captions using Llama 3.2 11B Vision (quantized, multi-image)."
    )
    parser.add_argument("--models-dir", default="3d_bench")
    parser.add_argument("--output", default="llama_multi_model_descriptions.json")
    parser.add_argument(
        "--model-name",
        default="neuralmagic/Llama-3.2-11B-Vision-Instruct-quantized.w4a16",
    )
    parser.add_argument("--max-images", type=int, default=6, help="Max images per multi-image attempt.")
    parser.add_argument("--gpu-memory", type=float, default=0.90, help="GPU memory utilization (0-1).")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()

    logger.info(f"Initializing {args.model_name} ...")
    llm = LLM(
        model=args.model_name,
        max_model_len=10192,
        max_num_seqs=8,
        limit_mm_per_prompt={"image": args.max_images},
        gpu_memory_utilization=args.gpu_memory,
    )
    processor = AutoProcessor.from_pretrained(args.model_name)
    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    script_start = time.time()
    descriptions = process_models_directory(llm, processor, sampling_params, args.models_dir, args.max_images)
    script_time = time.time() - script_start

    with open(args.output, "w") as f:
        json.dump(descriptions, f, indent=2)

    total = len(descriptions)
    successful = sum(1 for d in descriptions.values() if not d["description"].startswith("Error:"))
    logger.info(f"Done in {script_time:.2f}s — {successful}/{total} successful")


if __name__ == "__main__":
    main()
