import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# list all models
models = list(genai.list_models())

for model in models:
    print(model)               # prints full object
    print("Model name:", model.name)  # most important
