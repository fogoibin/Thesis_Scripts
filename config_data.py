import os
from dotenv import load_dotenv
load_dotenv()

def get_openai_key():
    openai_key = os.getenv("OPENAI_API_KEY")
    return openai_key

def get_openai_organisation():
    organisation = os.getenv("OPENAI_ORGANISATION")
    return organisation

def get_pinecone_key():
    pinecone_key = os.getenv("PINECONE_API_KEY")
    return pinecone_key

