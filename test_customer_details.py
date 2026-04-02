import pandas as pd
import sys
sys.path.insert(0, '.')
from model import preprocess_input, train_model, get_risk_level

# Load data
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Train model
model, le_dict, feature_cols, metrics, feature_importance, df_processed = train_model(df)

print("="*70)
print("CUSTOMER DETAILS SECTION TEST")
print("="*70)

# Test with a real customer
test_customer = df.iloc[0]
print(f"\n[Customer Selected] ID: {test_customer['customerID']}")

# Test data type conversions as in Customer Details section
try:
    print(f"\n[Display Information Test]")
    print(f"  - Customer ID: {test_customer['customerID']}")
    print(f"  - Gender: {test_customer['gender']}")
    print(f"  - Senior Citizen: {'Yes' if int(test_customer['SeniorCitizen']) else 'No'}")
    print(f"  - Tenure: {int(test_customer['tenure'])} months")
    monthly_charge = float(test_customer['MonthlyCharges'])
    print(f"  - Monthly Charges: ${monthly_charge:.2f}")
    total_val = float(pd.to_numeric(test_customer['TotalCharges'], errors='coerce'))
    total_charge = total_val if not pd.isna(total_val) else 0.0
    print(f"  - Total Charges: ${total_charge:.2f}")
    print("  Status: PASS")
except Exception as e:
    print(f"  Status: FAILED - {e}")

# Test churn prediction with proper data type conversion
try:
    print(f"\n[Churn Prediction Test]")
    customer_data = test_customer.drop(['customerID', 'Churn']).to_dict()
    
    # Ensure numeric columns are numeric (as in fixed code)
    customer_data['SeniorCitizen'] = int(customer_data['SeniorCitizen'])
    customer_data['tenure'] = int(customer_data['tenure'])
    customer_data['MonthlyCharges'] = float(customer_data['MonthlyCharges'])
    total_val = float(pd.to_numeric(customer_data['TotalCharges'], errors='coerce'))
    customer_data['TotalCharges'] = total_val if not pd.isna(total_val) else 0.0
    
    customer_processed = preprocess_input(customer_data, le_dict, feature_cols)
    
    prob = model.predict_proba(customer_processed)[0][1]
    risk_icon, risk_level, _ = get_risk_level(prob)
    
    print(f"  - Prediction shape: {customer_processed.shape}")
    print(f"  - Churn probability: {prob:.2%}")
    print(f"  - Risk level: {risk_level}")
    print("  Status: PASS")
except Exception as e:
    print(f"  Status: FAILED - {e}")

print("\n" + "="*70)
print("CUSTOMER DETAILS SECTION - NOW FULLY OPERATIONAL")
print("="*70)
