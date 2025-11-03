💓 Heartbeat Project

A Heart Disease Prediction Web Application built using Python, Flask, and Machine Learning.
This project helps predict the likelihood of heart disease based on various medical parameters entered by the user.

🧠 Project Overview

The Heartbeat Project uses a machine learning model trained on real medical data to predict the probability of heart disease.
It provides a simple web interface where users can input their health details and instantly receive a prediction result.

🚀 Features

🧩 Heart disease prediction using ML model (model.pkl)

💻 User-friendly web interface (Flask + HTML + CSS)

🩺 Input form for multiple health parameters

📊 Model trained on proc_cleveland.csv dataset

🧠 Data preprocessing with scaler.pkl

🗃️ SQLite database (heart_disease.db) for data management

🛠️ Technologies Used

Python 3

Flask – Web framework

HTML, CSS (Bootstrap) – Frontend design

Scikit-learn – Machine Learning

Pandas & NumPy – Data processing

SQLite3 – Database

📂 Project Structure
Heartbeat-Project/
│
├── static/css/              # Stylesheets
├── templates/               # HTML templates
│   ├── index.html
│   └── result.html
│
├── app.py                   # Main Flask application
├── 1.py                     # Additional script
├── heart_disease.db         # Database file
├── model.pkl                # Trained ML model
├── scaler.pkl               # Scaler used for preprocessing
├── proc_cleveland.csv       # Dataset
├── requirements.txt         # Project dependencies
├── SETUP.md                 # Setup guide
├── run.bat                  # Batch file to run the app
└── Heartbeat Project.code-workspace  # VS Code settings

⚙️ Installation & Setup

Clone the repository

git clone https://github.com/karthikjadhav3916/Heartbeat-Project.git


Navigate into the project folder

cd Heartbeat-Project


Install the required dependencies

pip install -r requirements.txt


Run the Flask app

python app.py


Open your browser and go to:

http://127.0.0.1:5000

📈 Machine Learning Details

Dataset: proc_cleveland.csv

Algorithm: Logistic Regression / Random Forest (depending on implementation)

Input Parameters: age, sex, chest pain type, blood pressure, cholesterol, fasting blood sugar, ECG, max heart rate, exercise angina, etc.

Output:

1 → High risk of heart disease

0 → Low risk of heart disease

🧩 Future Enhancements

Add real-time data visualization (charts and graphs)

Deploy the project on Render / Heroku

Implement user authentication system

Improve UI design
