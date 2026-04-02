import os
import torch
import numpy as np
from PIL import Image
import clip
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path

class ClipSimilarityCalculator:
    """
    Calculates similarity between text prompts and rendered images using CLIP embeddings.
    """
    
    def __init__(self, clip_model: str = "ViT-B/32"):
        """Initialize the CLIP similarity calculator."""
        print(f"Initializing CLIP similarity calculator with model: {clip_model}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        try:
            self.model, self.preprocess = clip.load(clip_model, device=self.device)
            print("CLIP model loaded successfully")
        except Exception as e:
            print(f"Failed to load CLIP model: {e}")
            raise RuntimeError(f"Failed to load CLIP model: {e}")
    
    def _preprocess_image(self, image_path: Union[str, Path]) -> Optional[torch.Tensor]:
        """Preprocess an image for CLIP."""
        try:
            image = Image.open(image_path).convert("RGB")
            return self.preprocess(image).unsqueeze(0).to(self.device)
        except Exception as e:
            print(f"Failed to process image {image_path}: {e}")
            return None
    
    def _get_text_embedding(self, text: str) -> torch.Tensor:
        """Get CLIP embedding for text."""
        with torch.no_grad():
            text_token = clip.tokenize([text]).to(self.device)
            text_embedding = self.model.encode_text(text_token)
            return text_embedding / text_embedding.norm(dim=-1, keepdim=True)
    
    def _get_image_embedding(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Get CLIP embedding for an image."""
        with torch.no_grad():
            image_embedding = self.model.encode_image(image_tensor)
            return image_embedding / image_embedding.norm(dim=-1, keepdim=True)
    
    def calculate_similarity_scores(self, text: str, image_paths: List[Union[str, Path]]) -> Dict:
        """
        Calculate similarity scores between text and multiple images.
        Returns average, max, and individual scores.
        """
        individual_scores = []
        valid_scores = []
        
        text_embedding = self._get_text_embedding(text)
        
        sorted_image_paths = sorted(image_paths, key=lambda x: str(x))
        
        for image_path in sorted_image_paths:
            image_tensor = self._preprocess_image(image_path)
            if image_tensor is not None:
                image_embedding = self._get_image_embedding(image_tensor)
                similarity = (text_embedding @ image_embedding.T).item()
                individual_scores.append(similarity)
                valid_scores.append(similarity)
            else:
                individual_scores.append(None)
        
        if valid_scores:
            average_score = sum(valid_scores) / len(valid_scores)
            max_score = max(valid_scores)
        else:
            average_score = 0.0
            max_score = 0.0
        
        return {
            "average_clip_score": average_score,
            "max_clip_score": max_score,
            "individual_scores": individual_scores,
            "num_valid_images": len(valid_scores)
        }


def calculate_clip_similarities(models_dir: Path, csv_file: str = "extracted_data.csv") -> None:
    """
    Calculate CLIP similarities for all models and update their JSON files.
    """
    print("Starting CLIP similarity calculation...")
    calculator = ClipSimilarityCalculator()
    
    descriptions_df = pd.read_csv(csv_file)
    descriptions_dict = dict(zip(descriptions_df['id'], descriptions_df['description']))
    
    model_dirs = [d for d in models_dir.iterdir() if d.is_dir()]
    
    if not model_dirs:
        print(f"No subdirectories found in {models_dir}")
        return
    
    results_data = []
    processed_count = 0
    
    for model_dir in model_dirs:
        try:
            model_id = model_dir.name
            
            if model_id not in descriptions_dict:
                print(f"Skipping {model_id}: No description found in CSV")
                continue
            
            text_prompt = descriptions_dict[model_id]
            
            png_files = list(model_dir.glob("*.png"))
            png_files = [f for f in png_files if f.name.endswith(('.png', '.jpg', '.jpeg'))]
            
            if not png_files:
                print(f"No images found for {model_id}")
                row_data = {
                    'id': model_id,
                    'max_clip_score': np.nan,
                    'average_clip_score': np.nan
                }
                for i in range(6):
                    col_name = f'img-{i+1}'
                    row_data[col_name] = np.nan
                avg_score = np.nan
                max_score = np.nan
            else:
                clip_results = calculator.calculate_similarity_scores(text_prompt, png_files)
                
                row_data = {
                    'id': model_id,
                    'average_clip_score': clip_results['average_clip_score'],
                    'max_clip_score': clip_results['max_clip_score']
                }
                
                individual_scores = clip_results['individual_scores']
                for i in range(6):
                    col_name = f'img-{i+1}'
                    if i < len(individual_scores):
                        row_data[col_name] = individual_scores[i]
                    else:
                        row_data[col_name] = None
                avg_score = clip_results['average_clip_score']
                max_score = clip_results['max_clip_score']
            
            results_data.append(row_data)
            processed_count += 1
            print(f"Processed {model_id} - Avg: {avg_score}, Max: {max_score}")
            
        except Exception as e:
            print(f"Error processing {model_dir.name}: {e}")
    
    if results_data:
        df = pd.DataFrame(results_data)
        csv_filename = f"clip_similarity_results_{models_dir.name}.csv"
        df.to_csv(csv_filename, index=False)
        print(f"Results saved to {csv_filename}")
        print(f"Processed {processed_count} models.")
    else:
        print("No data to save.")


if __name__ == "__main__":
    models_dir = Path("gemini-2.5-pro")
    calculate_clip_similarities(models_dir)
