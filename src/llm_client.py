import ollama
import time
import json

class LocalLLM:
    def __init__(self, model):
        self.model = model

    def generate(self, prompt):
        start = time.time()

        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )

        latency = time.time() - start
        output = response["message"]["content"]

        return output, latency

    def generate_json(self, prompt):
        """
        Forces JSON parsing.
        Critical for turning LLM output into datasets.
        Handles markdown code blocks and extra text.
        """
        output, latency = self.generate(prompt)

        try:
            # Try direct parsing first
            parsed = json.loads(output)
        except:
            # Try to extract JSON from markdown code blocks
            import re
            
            # Look for JSON in code blocks with or without language identifier
            patterns = [
                r'```json\s*(\{.*?\})\s*```',  # ```json ... ```
                r'```\s*(\{.*?\})\s*```',      # ``` ... ```
                r'(\{.*?\})',                   # Just the JSON object
            ]
            
            for pattern in patterns:
                match = re.search(pattern, output, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group(1))
                        return parsed, latency
                    except:
                        continue
            
            # If all else fails, return error
            parsed = {"error": "invalid_json", "raw": output}

        return parsed, latency
