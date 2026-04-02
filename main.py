import csv
import os
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv
from generate.llm import BlenderLLM
from generate.llm_openai import BlenderLLMOpenAI
from generate.llm_anthropic import BlenderLLMAnthropic
from generate.llm_google import BlenderLLMGoogle
from blender_render import render_python_directory
from clip_similarity import calculate_clip_similarities

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="CodeGen-3D: A Benchmark for Evaluating LLMs in Zero-Shot and Iterative 3D Modeling in Blender")
    parser.add_argument("--model", type=str, default="gemini-2.5-pro", help="The LLM to use for code generation.")
    parser.add_argument("--output-dir", type=str, default=None, help="The base directory to save generated files. Defaults to the model name.")
    parser.add_argument("--input-csv", type=str, default="merged_descriptions.csv", help="Path to the input CSV file with descriptions.")
    parser.add_argument("--skip-generation", action="store_true", help="Skip the code generation step.")
    parser.add_argument("--skip-rendering", action="store_true", help="Skip the Blender rendering step.")
    parser.add_argument("--skip-clip", action="store_true", help="Skip the CLIP similarity calculation step.")
    args = parser.parse_args()

    if "gpt" in args.model:
        llm = BlenderLLMOpenAI(args.model)
    elif "o4" in args.model or "o3" in args.model:
        llm = BlenderLLMOpenAI(args.model)
    elif "claude" in args.model:
        llm = BlenderLLMAnthropic(args.model)
    elif "gemini" in args.model:
        llm = BlenderLLMGoogle(args.model)
    else:
        llm = BlenderLLM(args.model)

    base_folder = args.output_dir if args.output_dir else args.model.replace("/", "_")
    os.makedirs(base_folder, exist_ok=True)

    if not args.skip_generation:
        print("Starting code generation...")
        with open(args.input_csv, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                id_value = row['id']
                description = row['description']
                
                folder_path = os.path.join(base_folder, str(id_value))
                os.makedirs(folder_path, exist_ok=True)
                
                try:
                    generated_code = llm.generate(description)
                except Exception as e:
                    print(f"Error generating code for ID {id_value}: {e}")
                    continue
                
                file_path = os.path.join(folder_path, f"{id_value}.py")
                with open(file_path, 'w', encoding='utf-8') as code_file:
                    code_file.write(generated_code)
                
                print(f"Generated code for ID {id_value} saved to {file_path}")
        print("Code generation complete.")

    if not args.skip_rendering:
        print("\nStarting Blender rendering...")
        render_python_directory(directory=base_folder)
        print("Blender rendering complete.")

    if not args.skip_clip:
        print("\nStarting CLIP similarity calculation...")
        calculate_clip_similarities(models_dir=Path(base_folder), csv_file=args.input_csv)
        print("CLIP similarity calculation complete.")

if __name__ == "__main__":
    main()
