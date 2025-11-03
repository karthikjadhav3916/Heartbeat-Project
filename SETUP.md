# Heart Disease Diagnosis App Setup Guide

This guide will help you set up and run the Heart Disease Diagnosis application.

## Prerequisites

- Python 3.7 or higher
- pip package manager

## Installation Steps

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

3. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Optional: Install MongoDB support**:
   If you want to use MongoDB for data storage (recommended for production):
   ```bash
   pip install pymongo==4.0.2
   ```

   If you encounter the "cannot import name 'SON' from 'bson'" error, try:
   ```bash
   pip uninstall pymongo bson
   pip install pymongo
   ```

## Running the Application

1. **Start the Flask application**:
   ```bash
   python app.py
   ```

2. **Access the application**:
   Open a web browser and navigate to:
   ```
   http://127.0.0.1:5000/
   ```

## Database Information

- By default, the application will use SQLite if MongoDB is not available
- SQLite database file is created as `heart_disease.db` in the application directory
- If MongoDB is available, it will connect to `mongodb://localhost:27017/` using database name `heart_disease_db`

## Troubleshooting

If you encounter any issues with MongoDB:

1. Ensure MongoDB server is running on your machine
2. Check the MongoDB connection settings in `app.py`
3. If you continue to have issues, the application will automatically fall back to SQLite
