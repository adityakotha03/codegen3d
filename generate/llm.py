from transformers import AutoModelForCausalLM, AutoTokenizer

class BlenderLLM:
    def __init__(self, model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
    
    def load_model(self):
        if self.model is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype="auto",
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self.model, self.tokenizer
    
    def _clean_code(self, code):
        code = code.strip()
        if code.startswith('```python'):
            code = code[9:]
        if code.startswith('```'):
            code = code[3:]
        if code.endswith('```'):
            code = code[:-3]
        return code.strip()
    
    def generate(self, prompt, max_new_tokens=512):
        model, tokenizer = self.load_model()
        
        template_functions = '''
import bpy
import math
import random
'''
        messages = [
            {"role": "system", "content": f"You are an expert in Blender Python scripting. Generate Python code that creates 3D objects or scenes in Blender based on the user's prompt. Focus only on creating the 3D objects - do not include camera setup, lighting, rendering, or file saving code.\n\nYour code should:\n1. Only create the requested 3D objects using Blender's Python API\n2. Include necessary imports (bpy, math, random)\n3. Use appropriate Blender functions to model, texture, and position objects\n4. Be clean, efficient, and well-organized\n\nStart with these basic imports:\n{template_functions}\n\nProvide ONLY the raw Python code without markdown formatting."},
            {"role": "user", "content": f"Create Blender Python code for the following: {prompt}"}
        ]
        
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        cleaned_code = self._clean_code(response)
        return cleaned_code

if __name__ == "__main__":
    llm = BlenderLLM()
    
    prompt = "create a simple cube"
    response = llm.generate(prompt)
    print(response)
    
    response2 = llm.generate("create a red sphere")
    print(response2)