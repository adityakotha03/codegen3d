# CodeGen-3D

CodeGen-3D is the official code and benchmark release for the paper ["CodeGen-3D: A Benchmark for Evaluating LLMs in Zero-Shot and Iterative 3D Modeling in Blender"](https://doi.org/10.1109/ACCESS.2026.3654948).

The repository is built around a simple evaluation pipeline:

1. Generate Blender Python scripts from text prompts.
2. Execute those scripts in Blender.
3. Render six views and export a `.glb`.
4. Score text-image alignment with CLIP.
5. Compare generated outputs against the benchmark references with a GPT-4o pairwise judge.

The main value of this repo is that the pipeline can also be reused outside the paper. If you already have your own text-to-Blender agent, you can plug it into the same rendering and evaluation setup as long as you follow the input and output conventions described below.

## What Is Included

- `merged_descriptions.csv`: the benchmark prompt file.
- `ground_truth/`: benchmark reference assets and six-view renders.
- `main.py`: generation, rendering, and CLIP scoring pipeline.
- `judge.py`: GPT-4o pairwise judge for benchmark comparisons.
- `blender_render.py`: Blender execution, six-view rendering, and `.glb` export.
- `clip_similarity.py`: CLIP-based scoring for rendered images.
- `generate/`: model-specific wrappers for OpenAI, Anthropic, Google, and local Hugging Face models.

## Requirements

- Python 3.10 or newer
- Blender 3.6+ with command-line execution enabled
- Enough disk space for generated scripts, renders, and `.glb` files
- API keys for whichever hosted models you want to use
- `OPENAI_API_KEY` if you want to run `judge.py`

GPU is optional. Blender rendering and CLIP scoring will run on CPU if needed, although GPU is strongly recommended for speed.

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Blender

Install Blender from [blender.org/download](https://www.blender.org/download/).

The renderer looks for Blender in this order:

1. `BLENDER_PATH`
2. `blender` on your system `PATH`
3. Common Windows install locations under `C:\Program Files\Blender Foundation\`

### 4. Create a `.env` file

Create a `.env` file in the repository root and add only the keys you actually need:

```env
BLENDER_PATH="C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"
OPENAI_API_KEY="your-openai-api-key"
ANTHROPIC_API_KEY="your-anthropic-api-key"
GOOGLE_API_KEY="your-google-api-key"
```

Notes:

- `BLENDER_PATH` is optional if Blender is already on your `PATH` or in one of the default Windows locations.
- `OPENAI_API_KEY` is needed for OpenAI generation and for `judge.py`.
- `ANTHROPIC_API_KEY` is needed for Claude models.
- `GOOGLE_API_KEY` is needed for Gemini models.

## Quick Start

### Run the full pipeline for one model

This runs generation, Blender rendering, and CLIP scoring:

```bash
python main.py --model gemini-2.5-pro --output-dir runs/gemini-2.5-pro
```

Another example:

```bash
python main.py --model gpt-4o --output-dir runs/gpt-4o
```

### Skip generation and evaluate scripts you already created

If another workflow already produced Blender Python files, organize them like this:

```text
my_run/
|-- <id>/
|   `-- <id>.py
|-- <id>/
|   `-- <id>.py
`-- ...
```

Then run:

```bash
python main.py --model external --output-dir my_run --input-csv my_prompts.csv --skip-generation
```

This will reuse the existing scripts, render them, and compute CLIP scores.

### Skip both generation and rendering

If your workflow already produced the six rendered views in the expected folder layout, you can compute CLIP only:

```bash
python main.py --model external --output-dir my_run --input-csv my_prompts.csv --skip-generation --skip-rendering
```

### Run the GPT-4o pairwise judge

After you have generated renders and a CLIP result CSV, compare them to the benchmark references:

```bash
python judge.py --generated-dir runs/gemini-2.5-pro --clip-gen clip_similarity_results_gemini-2.5-pro.csv --output judge_gemini-2.5-pro.csv
```

`judge.py` uses:

- `merged_descriptions.csv` as the default description file
- `ground_truth/` as the default reference render directory
- the highest-CLIP view from the reference set and generated set for each item

## Main Pipeline Arguments

`main.py` supports the following controls:

- `--model`: model identifier used for generation
- `--output-dir`: run directory for scripts, renders, and `.glb` files
- `--input-csv`: CSV containing at least `id` and `description`
- `--skip-generation`: reuse existing `.py` files
- `--skip-rendering`: reuse existing renders
- `--skip-clip`: skip CLIP scoring

Examples:

```bash
python main.py --model claude-3-5-sonnet-20241022 --output-dir runs/claude-sonnet
```

```bash
python main.py --model gpt-4o --output-dir runs/gpt-4o --skip-generation
```

```bash
python main.py --model external --output-dir my_run --input-csv my_prompts.csv --skip-generation --skip-rendering
```

## Input and Output Contract

This is the most important section if you want to adapt CodeGen-3D to another workflow.

### Input CSV format for `main.py`

At minimum, your CSV needs:

```csv
id,description
sample_001,"a red chair with four legs"
sample_002,"a low-poly globe with blue oceans"
```

Only `id` and `description` are required for generation and CLIP scoring.

### Expected script layout

For each `id`, `main.py` writes or expects:

```text
<output-dir>/
`-- <id>/
    `-- <id>.py
```

### Rendered outputs

After `blender_render.py` runs, each item folder contains:

```text
<output-dir>/
`-- <id>/
    |-- <id>.py
    |-- <id>.glb
    |-- <id>_1.png
    |-- <id>_2.png
    |-- <id>_3.png
    |-- <id>_4.png
    |-- <id>_5.png
    `-- <id>_6.png
```

### CLIP result CSV

`clip_similarity.py` writes a file named:

```text
clip_similarity_results_<output-dir-name>.csv
```

The CSV contains:

- `id`
- `average_clip_score`
- `max_clip_score`
- `img-1` through `img-6`

### Judge input requirements

`judge.py` expects:

- a description CSV with `id` and `description`
- a reference CLIP CSV with `id` and `img-1` through `img-6`
- a generated CLIP CSV with `id` and `img-1` through `img-6`
- a reference image directory
- a generated image directory

The default benchmark configuration already satisfies those requirements with:

- `merged_descriptions.csv`
- `ground_truth/`
- your generated run directory
- your generated CLIP CSV

## Reusing the Pipeline in Other Workflows

You do not need to use the built-in LLM wrappers to use this repo.

### Case 1: You already generate Blender code elsewhere

Use your own generator, but write one script per prompt using this layout:

```text
<run-dir>/<id>/<id>.py
```

Then call:

```bash
python main.py --model external --output-dir <run-dir> --input-csv <your-csv> --skip-generation
```

### Case 2: You already have rendered images

If your external system already produced six views per sample:

```text
<run-dir>/<id>/<id>_1.png
...
<run-dir>/<id>/<id>_6.png
```

Then call:

```bash
python main.py --model external --output-dir <run-dir> --input-csv <your-csv> --skip-generation --skip-rendering
```

### Case 3: You want to benchmark a different dataset

You can swap in a new dataset as long as you keep the same schema.

You will need:

- a CSV with `id,description`
- a reference directory with per-id images
- a reference CLIP CSV with `id,img-1,...,img-6`
- a generated directory in the same per-id layout
- a generated CLIP CSV

Then point `judge.py` to those paths:

```bash
python judge.py --descriptions your_descriptions.csv --ground-truth-dir your_reference_dir --generated-dir your_generated_dir --clip-gt your_reference_clip.csv --clip-gen your_generated_clip.csv --output your_judge_results.csv
```

## Practical Notes

- CLIP model weights may download on first use.
- Blender renders six views for each sample and exports a `.glb`.
- The pipeline currently processes items sequentially.
- If you run multiple models, use a separate `--output-dir` for each run.
- The benchmark `ground_truth/` directory is tied to the IDs in `merged_descriptions.csv`.

## License

The source code in this repository is released under the MIT License.

The benchmark data and reference assets are different. The `ground_truth/` contents are derived from Objaverse and related upstream sources, so this repository does not grant new rights over those 3D assets beyond their original licenses and terms. If you reuse, redistribute, or extend the dataset portion of this benchmark, you are responsible for checking the applicable Objaverse and upstream asset licenses.

## Citation

If you use this repository, please cite the paper:

```text
@article{ji2026codegen,
  title={CodeGen-3D: A Benchmark for Evaluating LLMs in Zero-Shot and Iterative 3D Modeling in Blender},
  author={Ji, Hao and Aditya, Kotha and Escalante, Sebastian and Qiu, Yunjian},
  journal={IEEE Access},
  year={2026},
  publisher={IEEE}
}
```
