from pymongo import MongoClient

try:
    client = MongoClient("mongodb://localhost:27017/")  # Change if using remote MongoDB
    db = client.test  # You can use any database name
    server_status = db.command("serverStatus")
    print("✅ MongoDB connected successfully!")
    print(f"Uptime (seconds): {server_status['uptime']}")
except Exception as e:
    print("❌ Failed to connect to MongoDB:", e)
