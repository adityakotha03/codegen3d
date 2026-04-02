import os
from dotenv import load_dotenv
import google.generativeai as genai

class BlenderLLMGoogle:
    """
    A class to interact with Google's Gemini models to generate Blender Python scripts,
    using the modern 'google-generativeai' library.
    """
    def __init__(self, model_name="gemini-1.5-flash-latest"):
        """
        Initializes the LLM client.

        Args:
            model_name (str): The name of the Gemini model to use.
        """
        load_dotenv()
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        """
        Configures the API key and initializes the GenerativeModel instance.
        This is called automatically on the first generation request.
        """
        if self.model is None:
            api_key = os.getenv('GOOGLE_API_KEY')
            if not api_key:
                raise ValueError("GOOGLE_API_KEY environment variable is not set")
            
            genai.configure(api_key=api_key)
            
            self.model = genai.GenerativeModel(self.model_name)

    def _clean_code(self, code):
        """
        Strips markdown formatting from the generated code string.
        """
        code = code.strip()
        if code.startswith('```python'):
            code = code[9:]
        elif code.startswith('```'):
            code = code[3:]
        
        if code.endswith('```'):
            code = code[:-3]
            
        return code.strip()

    def generate(self, prompt, max_tokens=65536): #4096
        """
        Generates Blender Python code based on a user prompt.

        Args:
            prompt (str): The user's request for the Blender script.
            max_tokens (int): The maximum number of tokens for the output.

        Returns:
            str: The generated and cleaned Python code, or an error message.
        """
        self._load_model()
        
        system_instruction = (
            "You are an expert in Blender Python scripting. Generate Python code that "
            "creates 3D objects or scenes in Blender based on the user's prompt. "
            "Focus only on creating the 3D objects—do not include camera setup, "
            "lighting, rendering, or file saving code.\n\n"
            "Your code should:\n"
            "1. Only create the requested 3D objects using Blender's Python API (bpy).\n"
            "2. Include necessary imports like 'bpy', 'math', and 'random' when needed.\n"
            "3. Be clean, efficient, and well-organized.\n"
            "4. Provide ONLY the raw Python code without any surrounding text or markdown formatting."
        )

        generation_config = {
            "max_output_tokens": max_tokens,
            "temperature": 1.0,
        }

        model_with_system_prompt = genai.GenerativeModel(
            self.model_name,
            system_instruction=system_instruction
        )

        try:
            response = model_with_system_prompt.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            if response.prompt_feedback.block_reason:
                return (f"Error: The prompt was blocked. "
                        f"Reason: {response.prompt_feedback.block_reason.name}")

            generated_code = response.text
            cleaned_code = self._clean_code(generated_code)
            return cleaned_code

        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            return f"# An error occurred: {e}"

if __name__ == "__main__":
    llm = BlenderLLMGoogle()
    
    prompt = "create a simple cube"
    response = llm.generate(prompt)
    print(response)
    
    response2 = llm.generate("create a red sphere")
    print(response2) 