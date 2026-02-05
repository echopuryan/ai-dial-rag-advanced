import os
from dotenv import load_dotenv

# Load variables from .env file into environment
load_dotenv()

API_KEY = os.getenv('DIAL_API_KEY', '')