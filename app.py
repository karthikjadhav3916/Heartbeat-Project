import numpy as np
from flask import Flask, request, render_template, redirect, url_for, jsonify, flash
import pickle
import os
import datetime
import json
from datetime import datetime, timedelta
import logging
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, PyMongoError

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'hearthealth2023'  # Required for flash messages
cur_dir = os.path.dirname(os.path.abspath(__file__))

# Load the model and scaler
try:
    model_path = os.path.join(cur_dir, 'model.pkl')
    scaler_path = os.path.join(cur_dir, 'scaler.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found at {scaler_path}")
        
    with open(model_path, 'rb') as model_file:
        model = pickle.load(model_file)
        
    with open(scaler_path, 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    
    logger.info("Model and scaler loaded successfully.")

except FileNotFoundError as e:
    logger.critical(f"Fatal Error: {e}. Ensure model.pkl and scaler.pkl are in the same directory as app.py.")
    # Exit or handle application startup failure gracefully if models are essential
    model = None
    scaler = None
    # Consider stopping the app if models are required
    # exit(1) 
except Exception as e:
    logger.critical(f"Fatal Error loading model or scaler: {str(e)}")
    model = None
    scaler = None
    # Consider stopping the app if models are required
    # exit(1)


# MongoDB configuration
MONGODB_URI = "mongodb://localhost:27017/" # Added trailing slash for clarity
db_client = None
db = None
patients_collection = None
checkups_collection = None

# Attempt MongoDB connection
try:
    db_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000) # Increased timeout slightly
    db_client.admin.command('ping') # Command to check connection
    db = db_client['heart_disease_db']
    patients_collection = db['patients']
    checkups_collection = db['checkups']
    logger.info("Successfully connected to MongoDB and collections.")
except ConnectionFailure as e:
    logger.critical(f"MongoDB connection failed: {e}")
    db_client = None # Ensure client is None if connection fails
    db = None
    patients_collection = None
    checkups_collection = None
    # Depending on criticality, you might want to raise the exception or exit
except PyMongoError as e:
     logger.critical(f"MongoDB error during initialization: {e}")
     db_client = None
     db = None
     patients_collection = None
     checkups_collection = None
except Exception as e:
    logger.critical(f"An unexpected error occurred during MongoDB setup: {str(e)}")
    db_client = None
    db = None
    patients_collection = None
    checkups_collection = None


# Check if database is available before processing requests
def check_db_available(func):
    """Decorator to check if MongoDB connection is active."""
    def wrapper(*args, **kwargs):
        if db_client is None or db is None or patients_collection is None or checkups_collection is None:
            logger.error("Database not available. Redirecting to an error page or home.")
            flash("Database connection is not available. Please try again later.", "danger")
            # Or render a specific error template
            return render_template('db_error.html'), 500 
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__ # Preserve function name for Flask routing
    return wrapper

# Check if model is available before prediction
def check_model_available(func):
    """Decorator to check if model and scaler are loaded."""
    def wrapper(*args, **kwargs):
        if model is None or scaler is None:
            logger.error("Model or scaler not loaded. Cannot perform prediction.")
            flash("Prediction service is unavailable. Please contact support.", "danger")
            # Or redirect to home with an error message
            stats = get_stats() # Try to get stats even if prediction fails
            return render_template('index.html', stats=stats, active_tab='diagnosis'), 500
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper


# Routes
@app.route('/')
@check_db_available # Ensure DB is available even on home page for stats
def home():
    stats = get_stats()
    return render_template('index.html', stats=stats, active_tab='diagnosis')

@app.route('/predict', methods=['POST'])
@check_db_available # Ensure DB is available for saving data
@check_model_available # Ensure model is available for prediction
def predict():
    # Get values from the form
    form_data = request.form.to_dict()
    
    # Extract patient information
    patient_id = form_data.pop('patient_id', '').strip() # Use strip() and default empty string
    name = form_data.pop('name', '').strip()
    age_str = form_data.pop('age', '0').strip()
    gender = form_data.pop('gender', '').strip()
    
    # Validate basic required fields
    if not name or not age_str or not gender:
        flash("Name, Age, and Gender are required.", "danger")
        stats = get_stats()
        return render_template('index.html', stats=stats, active_tab='diagnosis')

    try:
        age = int(age_str)
        if age <= 0: raise ValueError("Age must be positive.")
    except ValueError:
        flash("Invalid Age provided.", "danger")
        stats = get_stats()
        return render_template('index.html', stats=stats, active_tab='diagnosis')

    # Prepare features for prediction and data saving
    # Use get with default 0 and convert to appropriate type
    features_mapping = {
        'trestbps': float(form_data.get('trestbps', '0').strip()),
        'chol': float(form_data.get('chol', '0').strip()),
        'fbs': int(form_data.get('fbs', '0').strip()),
        'restecg': int(form_data.get('restecg', '0').strip()),
        'thalach': float(form_data.get('thalach', '0').strip()),
        'exang': int(form_data.get('exang', '0').strip())
    }
    
    # Basic validation for features used in prediction (trestbps, chol)
    # Add more comprehensive validation as needed based on model training data
    if features_mapping['trestbps'] <= 0 or features_mapping['chol'] <= 0:
         flash("Blood Pressure and Cholesterol must be positive values.", "danger")
         stats = get_stats()
         return render_template('index.html', stats=stats, active_tab='diagnosis')


    # Convert only the *relevant* features for scaling and prediction
    # NOTE: The original code only scaled 'trestbps' and 'chol'. 
    # This might be incorrect if the model was trained on more features.
    # Assuming for now the model was trained only on scaled trestbps and chol as per original code.
    # If the model uses more features (like the 6 collected), the `features_array` and `scaler.transform` need adjustment.
    # For this refactor, I'll stick to the original logic of scaling only 'trestbps' and 'chol'.
    features_for_scaling = [features_mapping['trestbps'], features_mapping['chol']]
    features_array = np.array(features_for_scaling).reshape(1, -1)
    
    try:
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        # Assuming model expects only the scaled features it was trained on
        # If the model expects all 6 features (scaled or not), this part needs correction
        prediction = int(model.predict(features_scaled)[0])
        result = 'Positive (High Risk)' if prediction == 1 else 'Negative (Low Risk)'
        flash(f'Diagnosis: {result}', "success") # Use flash for prediction result
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        flash(f"An error occurred during prediction: {str(e)}", "danger")
        stats = get_stats()
        return render_template('index.html', stats=stats, active_tab='diagnosis')

    # Save data to MongoDB
    timestamp = datetime.now()
    
    try:
        # Check if patient exists
        patient = patients_collection.find_one({'patient_id': patient_id})
        
        if not patient:
            # Create new patient
            if not patient_id: # Generate ID if form didn't provide one
                 patient_id = f"PT{timestamp.strftime('%Y%m%d%H%M%S%f')}" # Add microseconds for better uniqueness
            patient_data = {
                'patient_id': patient_id,
                'name': name,
                'age': age,
                'gender': gender,
                'created_at': timestamp,
                'updated_at': timestamp
            }
            patients_collection.insert_one(patient_data)
            logger.info(f"New patient created: {patient_id}")
        else:
            # Update existing patient
            patients_collection.update_one(
                {'patient_id': patient_id},
                {'$set': {
                    'name': name,
                    'age': age,
                    'gender': gender,
                    'updated_at': timestamp
                }}
            )
            logger.info(f"Patient updated: {patient_id}")

        # Save checkup data
        checkup_data = {
            'patient_id': patient_id,
            'trestbps': features_mapping['trestbps'],
            'chol': features_mapping['chol'],
            'fbs': features_mapping['fbs'],
            'restecg': features_mapping['restecg'],
            'thalach': features_mapping['thalach'],
            'exang': features_mapping['exang'],
            'prediction': prediction,
            'timestamp': timestamp # Store as datetime object
        }
        checkups_collection.insert_one(checkup_data)
        logger.info(f"Checkup saved for patient: {patient_id}")

    except PyMongoError as e:
        logger.error(f"Error saving data to MongoDB: {str(e)}")
        flash(f"An error occurred while saving data: {str(e)}", "danger")
    except Exception as e:
         logger.error(f"An unexpected error occurred during data saving: {str(e)}")
         flash(f"An unexpected error occurred while saving data: {str(e)}", "danger")


    # Redirect to home or patients page after saving, displaying flash messages
    # Using redirect prevents form resubmission on refresh
    # Redirecting to patients page might be better to see the saved entry
    # return redirect(url_for('patients')) 
    # Or stay on home and refresh stats
    stats = get_stats()
    return render_template('index.html', prediction_text=f'Diagnosis: {result}', stats=stats, active_tab='diagnosis')


@app.route('/patients')
@check_db_available
def patients():
    patients_list = []
    try:
        # MongoDB query: Find all patients sorted by updated_at descending
        patients_list_cursor = patients_collection.find().sort('updated_at', -1)
        
        for patient in patients_list_cursor:
            # Find the latest checkup for each patient
            latest_checkup = checkups_collection.find_one(
                {'patient_id': patient['patient_id']},
                sort=[('timestamp', -1)]
            )
            if latest_checkup:
                patient['latest_checkup'] = latest_checkup
                # Convert timestamp (datetime object) to string format for display
                if isinstance(latest_checkup.get('timestamp'), datetime):
                    patient['latest_timestamp_str'] = latest_checkup['timestamp'].strftime('%Y-%m-%d %H:%M')
                else:
                    patient['latest_timestamp_str'] = str(latest_checkup.get('timestamp', 'N/A'))
            else:
                 patient['latest_checkup'] = None
                 patient['latest_timestamp_str'] = 'No checkups'
            
            patients_list.append(patient)
            
        logger.info(f"Found {len(patients_list)} patients in database")
    except PyMongoError as e:
        logger.error(f"Error fetching patients from MongoDB: {str(e)}")
        flash(f"Error loading patient list: {str(e)}", "danger")
        patients_list = [] # Ensure list is empty on error
    except Exception as e:
        logger.error(f"An unexpected error occurred fetching patients: {str(e)}")
        flash(f"An unexpected error occurred loading patient list: {str(e)}", "danger")
        patients_list = []

    # Get statistics to pass to template (optional, but consistent with index)
    stats = get_stats() # This also has DB check
    return render_template('index.html', patients=patients_list, active_tab='patients', stats=stats)

@app.route('/patient/<patient_id>')
@check_db_available
def patient_detail(patient_id):
    patient = None
    checkups = []
    
    try:
        # Find the patient by patient_id
        patient = patients_collection.find_one({'patient_id': patient_id})
        
        if not patient:
            flash(f"Patient with ID {patient_id} not found.", "warning")
            return redirect(url_for('patients')) # Redirect if patient not found
        
        # Get patient's checkups/history, sorted by timestamp descending
        checkups = list(checkups_collection.find(
            {'patient_id': patient_id}
        ).sort('timestamp', -1))
        
        # Add history and latest checkup to the patient object
        patient['history'] = checkups
        patient['latest_checkup'] = checkups[0] if checkups else None
        
    except PyMongoError as e:
        logger.error(f"Error fetching patient detail for {patient_id} from MongoDB: {str(e)}")
        flash(f"Error loading patient details: {str(e)}", "danger")
        return redirect(url_for('patients')) # Redirect on error
    except Exception as e:
        logger.error(f"An unexpected error occurred fetching patient detail for {patient_id}: {str(e)}")
        flash(f"An unexpected error occurred loading patient details: {str(e)}", "danger")
        return redirect(url_for('patients'))
        
    return render_template('patient_detail.html', patient=patient)

@app.route('/edit_patient/<patient_id>', methods=['GET', 'POST'])
@check_db_available
def edit_patient(patient_id):
    patient = None
    try:
        # Get patient data
        patient = patients_collection.find_one({'patient_id': patient_id})
        
        if not patient:
            flash(f"Patient with ID {patient_id} not found.", "warning")
            return redirect(url_for('patients'))

    except PyMongoError as e:
        logger.error(f"Error fetching patient data for editing {patient_id}: {str(e)}")
        flash(f"Error loading patient data for editing: {str(e)}", "danger")
        return redirect(url_for('patients'))
    except Exception as e:
        logger.error(f"An unexpected error occurred fetching patient data for editing {patient_id}: {str(e)}")
        flash(f"An unexpected error occurred loading patient data for editing: {str(e)}", "danger")
        return redirect(url_for('patients'))


    if request.method == 'POST':
        # Update patient data
        form_data = request.form.to_dict()
        timestamp = datetime.now()
        
        try:
            age_str = form_data.get('age', '0').strip()
            try:
                age = int(age_str)
                if age <= 0: raise ValueError("Age must be positive.")
            except ValueError:
                 flash("Invalid Age provided. Patient not updated.", "danger")
                 # Re-render edit page with current patient data and error
                 return render_template('edit_patient.html', patient=patient)

            result = patients_collection.update_one(
                {'patient_id': patient_id},
                {'$set': {
                    'name': form_data.get('name', '').strip(),
                    'age': age,
                    'gender': form_data.get('gender', '').strip(),
                    'updated_at': timestamp
                }}
            )
            
            if result.modified_count > 0:
                 flash(f"Patient {patient_id} updated successfully.", "success")
            elif result.matched_count > 0:
                 flash(f"Patient {patient_id} found, but no changes were made.", "info")
            else:
                 flash(f"Patient {patient_id} not found for update.", "warning")
                 
        except PyMongoError as e:
            logger.error(f"Error updating patient {patient_id} in MongoDB: {str(e)}")
            flash(f"Error updating patient: {str(e)}", "danger")
        except Exception as e:
            logger.error(f"An unexpected error occurred updating patient {patient_id}: {str(e)}")
            flash(f"An unexpected error occurred updating patient: {str(e)}", "danger")

        return redirect(url_for('patient_detail', patient_id=patient_id))
    
    # For GET request, render the edit page with patient data
    return render_template('edit_patient.html', patient=patient)

@app.route('/delete_patient/<patient_id>')
@check_db_available
def delete_patient(patient_id):
    try:
        # Delete checkups first to maintain referential integrity conceptually,
        # although MongoDB doesn't enforce it like RDBMS.
        checkup_delete_result = checkups_collection.delete_many({'patient_id': patient_id})
        logger.info(f"Deleted {checkup_delete_result.deleted_count} checkups for patient {patient_id}.")
        
        # Delete the patient
        patient_delete_result = patients_collection.delete_one({'patient_id': patient_id})
        
        if patient_delete_result.deleted_count > 0:
            flash(f"Patient {patient_id} and their checkups deleted successfully.", "success")
            logger.info(f"Patient {patient_id} deleted.")
        else:
            flash(f"Patient {patient_id} not found for deletion.", "warning")
            logger.warning(f"Patient {patient_id} not found for deletion.")
            
    except PyMongoError as e:
        logger.error(f"Error deleting patient {patient_id} from MongoDB: {str(e)}")
        flash(f"Error deleting patient: {str(e)}", "danger")
    except Exception as e:
        logger.error(f"An unexpected error occurred deleting patient {patient_id}: {str(e)}")
        flash(f"An unexpected error occurred deleting patient: {str(e)}", "danger")
        
    return redirect(url_for('patients'))

@app.route('/dashboard')
@check_db_available
def dashboard():
    # Get overall statistics
    stats = get_stats() # Already has DB check
    
    # Get monthly statistics
    monthly_stats = get_monthly_stats() # Add DB check inside
    
    # Get age distribution statistics
    age_stats = get_age_stats() # Add DB check inside
    
    # Get scatter plot data for BP vs Cholesterol
    scatter_data = get_scatter_data() # Add DB check inside
    
    return render_template('index.html', stats=stats, monthly_stats=monthly_stats, 
                          age_stats=age_stats, scatter_data=scatter_data, active_tab='statistics')

# Helper functions (Refactored to use only MongoDB and include error handling)
def get_stats():
    """Calculate overall statistics using MongoDB"""
    total_patients = 0
    positive_cases = 0
    negative_cases = 0
    today_cases = 0
    risk_percentage = 0
    
    # Check database availability before querying
    if db_client is None or patients_collection is None or checkups_collection is None:
         logger.error("DB connection not available in get_stats.")
         # Return default zero stats or raise an error
         return { 'total_patients': 0, 'positive_cases': 0, 'negative_cases': 0, 'today_cases': 0, 'risk_percentage': 0 }

    try:
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow = today + timedelta(days=1)
        
        total_patients = patients_collection.count_documents({})
        positive_cases = checkups_collection.count_documents({'prediction': 1})
        negative_cases = checkups_collection.count_documents({'prediction': 0})
        today_cases = checkups_collection.count_documents({
            'timestamp': {'$gte': today, '$lt': tomorrow}
        })
        
        if (positive_cases + negative_cases) > 0:
            risk_percentage = round((positive_cases / (positive_cases + negative_cases)) * 100, 1)
        
    except PyMongoError as e:
        logger.error(f"Error getting statistics from MongoDB: {str(e)}")
        # Return default zero stats on error
        return { 'total_patients': 0, 'positive_cases': 0, 'negative_cases': 0, 'today_cases': 0, 'risk_percentage': 0 }
    except Exception as e:
        logger.error(f"An unexpected error occurred in get_stats: {str(e)}")
        return { 'total_patients': 0, 'positive_cases': 0, 'negative_cases': 0, 'today_cases': 0, 'risk_percentage': 0 }

    return {
        'total_patients': total_patients,
        'positive_cases': positive_cases,
        'negative_cases': negative_cases,
        'today_cases': today_cases,
        'risk_percentage': risk_percentage
    }

def get_monthly_stats():
    """Get monthly statistics for the past 6 months using MongoDB"""
    now = datetime.now()
    months = []
    positive_cases_list = []
    negative_cases_list = []
    
    # Check database availability before querying
    if db_client is None or checkups_collection is None:
        logger.error("DB connection not available in get_monthly_stats.")
        return { 'months': json.dumps([]), 'positive_cases': json.dumps([]), 'negative_cases': json.dumps([]) }

    try:
        # Iterate through the last 6 months (including the current month)
        for i in range(6):
            # Calculate the start of the month i months ago
            # This method handles year rollovers correctly
            year = now.year - (now.month - (6 - i)) // 12
            month = (now.month - (6 - i) - 1) % 12 + 1
            
            month_start = datetime(year, month, 1)
            
            # Calculate the start of the next month to use as the end boundary
            if month == 12:
                month_end = datetime(year + 1, 1, 1)
            else:
                month_end = datetime(year, month + 1, 1)
            
            # Count cases for this month using $gte and $lt
            pos = checkups_collection.count_documents({
                'prediction': 1,
                'timestamp': {'$gte': month_start, '$lt': month_end}
            })
            
            neg = checkups_collection.count_documents({
                'prediction': 0,
                'timestamp': {'$gte': month_start, '$lt': month_end}
            })
            
            months.append(month_start.strftime('%b %Y'))
            positive_cases_list.append(pos)
            negative_cases_list.append(neg)
            
    except PyMongoError as e:
        logger.error(f"Error getting monthly statistics from MongoDB: {str(e)}")
        months = []
        positive_cases_list = []
        negative_cases_list = []
    except Exception as e:
         logger.error(f"An unexpected error occurred in get_monthly_stats: {str(e)}")
         months = []
         positive_cases_list = []
         negative_cases_list = []

    return {
        'months': json.dumps(months),
        'positive_cases': json.dumps(positive_cases_list),
        'negative_cases': json.dumps(negative_cases_list)
    }

def get_age_stats():
    """Get age distribution statistics using MongoDB"""
    # Age groups
    age_groups = ['<30', '30-40', '41-50', '51-60', '61-70', '>70']
    positive_cases = [0] * len(age_groups)
    negative_cases = [0] * len(age_groups)
    
    # Check database availability before querying
    if db_client is None or patients_collection is None or checkups_collection is None:
         logger.error("DB connection not available in get_age_stats.")
         return { 'age_groups': json.dumps(age_groups), 'positive_cases': json.dumps(positive_cases), 'negative_cases': json.dumps(negative_cases) }

    try:
        # Get all patients from MongoDB
        patients_list_cursor = patients_collection.find({}, {'patient_id': 1, 'age': 1}) # Project only needed fields
        
        for patient in patients_list_cursor:
            age = patient.get('age', 0)
            
            # Find the latest checkup prediction for this patient
            latest_checkup = checkups_collection.find_one(
                {'patient_id': patient['patient_id']},
                sort=[('timestamp', -1)],
                projection={'prediction': 1} # Only retrieve the prediction field
            )
            
            prediction = latest_checkup.get('prediction') if latest_checkup else None
            
            if prediction is not None: # Only count if a prediction exists
                # Determine age group index
                if age < 30:
                    idx = 0
                elif age <= 40:
                    idx = 1
                elif age <= 50:
                    idx = 2
                elif age <= 60:
                    idx = 3
                elif age <= 70:
                    idx = 4
                else: # age > 70
                    idx = 5
                    
                # Increment count
                if prediction == 1:
                    positive_cases[idx] += 1
                else: # prediction == 0
                    negative_cases[idx] += 1
                    
    except PyMongoError as e:
        logger.error(f"Error getting age statistics from MongoDB: {str(e)}")
        positive_cases = [0] * len(age_groups)
        negative_cases = [0] * len(age_groups)
    except Exception as e:
        logger.error(f"An unexpected error occurred in get_age_stats: {str(e)}")
        positive_cases = [0] * len(age_groups)
        negative_cases = [0] * len(age_groups)


    return {
        'age_groups': json.dumps(age_groups),
        'positive_cases': json.dumps(positive_cases),
        'negative_cases': json.dumps(negative_cases)
    }

def get_scatter_data():
    """Get data for BP vs Cholesterol scatter plot using MongoDB"""
    positive_data = []
    negative_data = []
    
    # Check database availability before querying
    if db_client is None or checkups_collection is None:
        logger.error("DB connection not available in get_scatter_data.")
        return { 'positive': json.dumps([]), 'negative': json.dumps([]) }

    try:
        # Retrieve relevant fields from all checkups
        checkups_cursor = checkups_collection.find({}, {'trestbps': 1, 'chol': 1, 'prediction': 1})
        
        for checkup in checkups_cursor:
            # Ensure fields exist and are numeric before adding
            trestbps = checkup.get('trestbps')
            chol = checkup.get('chol')
            prediction = checkup.get('prediction')

            if isinstance(trestbps, (int, float)) and isinstance(chol, (int, float)) and prediction is not None:
                data_point = {'x': trestbps, 'y': chol}
                if prediction == 1:
                    positive_data.append(data_point)
                else: # prediction == 0
                    negative_data.append(data_point)
                    
    except PyMongoError as e:
        logger.error(f"Error getting scatter plot data from MongoDB: {str(e)}")
        positive_data = []
        negative_data = []
    except Exception as e:
        logger.error(f"An unexpected error occurred in get_scatter_data: {str(e)}")
        positive_data = []
        negative_data = []

    return {
        'positive': json.dumps(positive_data),
        'negative': json.dumps(negative_data)
    }
    
@app.route('/db_error')
def db_error():
    """Render a dedicated database error page."""
    return render_template('db_error.html'), 500

@app.errorhandler(404)
def page_not_found(e):
    """Handle 404 errors."""
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    """Handle internal server errors."""
    logger.exception("An internal server error occurred:")
    return render_template('500.html'), 500


if __name__ == "__main__":
    # Note: In production, avoid debug=True and use a production-ready WSGI server
    app.run(debug=True)