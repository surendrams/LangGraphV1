from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()

client = MongoClient(os.environ["MONGODB_URI"])
db = client["chat_db"]
collection = db["chat_history"]

def save_chat(user: str, state: dict):
    collection.insert_one({
        "user": user,
        "messages": state["messages"]
    })

def load_chat(user: str):
    doc = collection.find_one({"user": user}, sort=[("_id", -1)])
    return doc["messages"] if doc else []
