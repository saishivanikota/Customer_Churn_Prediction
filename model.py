import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# GLOBAL LABEL ENCODERS DICTIONARY
# ============================================================================
le_dict = {}

# ============================================================================
# TRAIN MODEL FUNCTION
# ============================================================================
def train_model(df):
    """
    Train the churn prediction model
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with customer data
    
    Returns:
    --------
    model : GradientBoostingClassifier
        Trained model
    le_dict : dict
        Dictionary of fitted label encoders
    feature_cols : Index
        Feature column names
    metrics : dict
        Model performance metrics
    feature_importance : pd.DataFrame
        Feature importance scores
    df_processed : pd.DataFrame
        Processed dataframe
    """
    global le_dict
    
    df_processed = df.copy()
    
    # Fix TotalCharges - convert to numeric
    df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
    df_processed['TotalCharges'] = df_processed['TotalCharges'].fillna(0)
    
    # Separate features and target
    X = df_processed.drop(['customerID', 'Churn'], axis=1)
    y = (df_processed['Churn'] == 'Yes').astype(int)
    
    # Encode categorical variables
    le_dict = {}
    categorical_cols = X.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Calculate metrics
    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'dataset_size': len(df_processed)
    }
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, le_dict, X.columns, metrics, feature_importance, df_processed


# ============================================================================
# PREPROCESSING FUNCTION
# ============================================================================
def preprocess_input(input_data, le_dict, feature_cols):
    """
    Preprocess customer input for prediction
    
    Parameters:
    -----------
    input_data : dict or pd.Series
        Customer data to preprocess
    le_dict : dict
        Dictionary of fitted label encoders
    feature_cols : Index
        Expected feature column names
    
    Returns:
    --------
    processed : pd.DataFrame
        Processed data ready for model prediction
    """
    if isinstance(input_data, dict):
        processed = pd.Series(input_data).to_frame().T
    else:
        processed = input_data.copy()
    
    # Encode categorical variables
    categorical_cols = processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col in le_dict:
            processed[col] = le_dict[col].transform(processed[col])
    
    # Ensure correct order
    processed = processed[feature_cols]
    return processed


# ============================================================================
# RISK LEVEL ASSESSMENT
# ============================================================================
def get_risk_level(probability):
    """
    Determine risk level based on churn probability
    
    Parameters:
    -----------
    probability : float
        Churn probability (0-1)
    
    Returns:
    --------
    risk_icon : str
        Risk icon with emoji
    risk_level : str
        Risk level name (High/Medium/Low)
    probability : float
        Original probability
    """
    if probability > 0.7:
        return "🔴 HIGH RISK", "High", probability
    elif probability > 0.4:
        return "🟡 MEDIUM RISK", "Medium", probability
    else:
        return "🟢 LOW RISK", "Low", probability


# ============================================================================
# BATCH PREDICTION
# ============================================================================
def batch_predict(df, model, le_dict, feature_cols):
    """
    Run predictions on a batch of customers
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with customer records
    model : GradientBoostingClassifier
        Trained model
    le_dict : dict
        Dictionary of fitted label encoders
    feature_cols : Index
        Expected feature column names
    
    Returns:
    --------
    predictions : np.ndarray
        Churn predictions (0/1)
    probabilities : np.ndarray
        Churn probabilities (0-1)
    risk_levels : np.ndarray
        Risk levels (Low/Medium/High)
    """
    # Prepare data
    df_processed = df.drop(['customerID', 'Churn'], axis=1, errors='ignore').copy()
    df_processed['TotalCharges'] = pd.to_numeric(
        df_processed['TotalCharges'], errors='coerce'
    ).fillna(0)
    
    # Encode categorical variables
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col in le_dict:
            df_processed[col] = le_dict[col].transform(df_processed[col])
    
    # Ensure correct column order
    df_processed = df_processed[feature_cols]
    
    # Predict
    predictions = model.predict(df_processed)
    probabilities = model.predict_proba(df_processed)[:, 1]
    
    # Assign risk levels
    risk_levels = np.array([
        'High' if p > 0.7 else 'Medium' if p > 0.4 else 'Low'
        for p in probabilities
    ])
    
    return predictions, probabilities, risk_levels


# ============================================================================
# MODEL SUMMARY
# ============================================================================
def get_model_summary(model, metrics, feature_importance):
    """
    Generate a summary of model performance and characteristics
    
    Parameters:
    -----------
    model : GradientBoostingClassifier
        Trained model
    metrics : dict
        Model performance metrics
    feature_importance : pd.DataFrame
        Feature importance scores
    
    Returns:
    --------
    summary : dict
        Model summary information
    """
    summary = {
        'algorithm': 'Gradient Boosting Classifier',
        'n_estimators': model.n_estimators,
        'max_depth': model.max_depth,
        'learning_rate': model.learning_rate,
        'features_count': model.n_features_in_,
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1_score': metrics['f1'],
        'dataset_size': metrics['dataset_size'],
        'top_features': feature_importance.head(10)
    }
    return summary


# ============================================================================
# SAVE CUSTOMER DATA
# ============================================================================
def save_customer(customer_data, csv_path='WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    """
    Save or update customer in the CSV dataset
    
    Parameters:
    -----------
    customer_data : dict
        Customer information to save
    csv_path : str
        Path to the CSV file
    
    Returns:
    --------
    success : bool
        True if saved successfully
    message : str
        Success or error message
    """
    try:
        # Load existing data
        df = pd.read_csv(csv_path)
        
        # Convert customer_data to DataFrame
        customer_df = pd.DataFrame([customer_data])
        
        # Ensure TotalCharges is float
        customer_df['TotalCharges'] = pd.to_numeric(customer_df['TotalCharges'], errors='coerce')
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Check if customer already exists
        if customer_data['customerID'] in df['customerID'].values:
            # Update existing customer
            df = df[df['customerID'] != customer_data['customerID']]
            df = pd.concat([df, customer_df], ignore_index=True)
            message = f"Customer {customer_data['customerID']} updated successfully!"
        else:
            # Add new customer
            df = pd.concat([df, customer_df], ignore_index=True)
            message = f"New customer {customer_data['customerID']} added successfully!"
        
        # Save back to CSV with proper formatting
        df.to_csv(csv_path, index=False)
        
        return True, message
    
    except Exception as e:
        return False, f"Error saving customer: {str(e)}"


# ============================================================================
# DELETE CUSTOMER DATA
# ============================================================================
def delete_customer(customer_id, csv_path='WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    """
    Delete customer from the CSV dataset
    
    Parameters:
    -----------
    customer_id : str
        Customer ID to delete
    csv_path : str
        Path to the CSV file
    
    Returns:
    --------
    success : bool
        True if deleted successfully
    message : str
        Success or error message
    """
    try:
        # Load existing data
        df = pd.read_csv(csv_path)
        
        # Check if customer exists
        if customer_id not in df['customerID'].values:
            return False, f"Customer {customer_id} not found!"
        
        # Delete customer
        df = df[df['customerID'] != customer_id]
        
        # Save back to CSV
        df.to_csv(csv_path, index=False)
        
        return True, f"Customer {customer_id} deleted successfully!"
    
    except Exception as e:
        return False, f"Error deleting customer: {str(e)}"
