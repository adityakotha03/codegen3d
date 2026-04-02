import os
from dotenv import load_dotenv
import anthropic

class BlenderLLMAnthropic:
    def __init__(self, model_name="claude-3-5-sonnet-20241022"):
        load_dotenv()
        self.model_name = model_name
        self.client = None
    
    def load_model(self):
        if self.client is None:
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY environment variable is not set")
            self.client = anthropic.Anthropic(api_key=api_key)
        return self.client
    
    def _clean_code(self, code):
        code = code.strip()
        if code.startswith('```python'):
            code = code[9:]
        if code.startswith('```'):
            code = code[3:]
        if code.endswith('```'):
            code = code[:-3]
        return code.strip()
    
    def generate(self, prompt, max_tokens=4096):
        client = self.load_model()
        
        template_functions = '''
import bpy
import math
import random
'''
        
        system_message = f"You are an expert in Blender Python scripting. Generate Python code that creates 3D objects or scenes in Blender based on the user's prompt. Focus only on creating the 3D objects - do not include camera setup, lighting, rendering, or file saving code.\n\nYour code should:\n1. Only create the requested 3D objects using Blender's Python API\n2. Include necessary imports (bpy, math, random)\n3. Use appropriate Blender functions to model, texture, and position objects\n4. Be clean, efficient, and well-organized\n\nStart with these basic imports:\n{template_functions}\n\nProvide ONLY the raw Python code without markdown formatting."
        
        user_message = f"Create Blender Python code for the following: {prompt}"
        
        response = client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            temperature=1.0,
            system=system_message,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )
        
        generated_code = response.content[0].text
        cleaned_code = self._clean_code(generated_code)
        return cleaned_code

if __name__ == "__main__":
    llm = BlenderLLMAnthropic()
    
    prompt = "create a simple cube"
    response = llm.generate(prompt)
    print(response)
    
    response2 = llm.generate("create a red sphere")
    print(response2) 