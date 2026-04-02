import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from model import train_model, preprocess_input, get_risk_level, batch_predict, get_model_summary, save_customer, delete_customer
import warnings
import os
warnings.filterwarnings('ignore')

# Get the directory of the script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(page_title="Customer Churn Prediction", layout="wide", initial_sidebar_state="expanded")

# Initialize session state for navigation
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'Home'
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = 0

# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
    <style>
    [data-testid="stMetricValue"] {
        font-size: 28px;
    }
    .kpi-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,.1);
    }
    .risk-high {
        color: #ff4444;
        font-weight: bold;
    }
    .risk-medium {
        color: #ffaa00;
        font-weight: bold;
    }
    .risk-low {
        color: #00dd00;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD AND CACHE DATA
# ============================================================================
@st.cache_data
def load_data():
    return pd.read_csv(CSV_PATH)

@st.cache_resource
def train_cached_model(df):
    """Wrapper to cache model training"""
    return train_model(df)

# ============================================================================
# LOAD DATA AND TRAIN MODEL
# ============================================================================
df = load_data()
model, le_dict, feature_cols, metrics, feature_importance, df_processed = train_cached_model(df)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_kpi_card(title, value, delta=None):
    """Create a KPI card"""
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.metric(label=title, value=value, delta=delta)

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================
with st.sidebar:
    st.title("🌐 Customer Churn Prediction")
    st.markdown("---")
    
    # Get current page index
    pages_list = ["Home", "Customers", "Predictions", "Analytics", "Model Info"]
    current_index = pages_list.index(st.session_state.current_page) if st.session_state.current_page in pages_list else 0
    
    selected = st.radio(
        "Navigation",
        pages_list,
        index=current_index,
        label_visibility="collapsed"
    )
    
    # Update session state when radio selection changes
    if selected != st.session_state.current_page:
        st.session_state.current_page = selected
        st.session_state.current_tab = 0  # Reset tab when changing pages
        st.rerun()
    
    page = st.session_state.current_page
    
    st.markdown("---")
    st.info("📊 Platform Status: Active\n🤖 Model: Trained\n📈 Accuracy: {:.1%}".format(metrics['accuracy']))

# ============================================================================
# PAGE: HOME
# ============================================================================
if page == "Home":
    st.title("🏠 Customer Churn Prediction Platform")
    st.subheader("Predict and reduce customer churn using ML")
    st.markdown("---")
    
    # KPI Cards Row
    col1, col2, col3, col4 = st.columns(4)
    
    total_customers = len(df)
    churned_customers = (df['Churn'] == 'Yes').sum()
    churn_rate = (churned_customers / total_customers) * 100
    active_customers = total_customers - churned_customers
    
    with col1:
        st.metric("👥 Total Customers", f"{total_customers:,}")
    with col2:
        st.metric("📉 Churn Rate", f"{churn_rate:.1f}%")
    with col3:
        st.metric("✅ Active Customers", f"{active_customers:,}")
    with col4:
        # High-risk estimate based on model predictions
        high_risk = sum(model.predict_proba(preprocess_input(row.to_dict(), le_dict, feature_cols))[0][1] > 0.7 
                       for _, row in df.drop(['customerID', 'Churn'], axis=1).iterrows() 
                       if len(row.to_dict()) == len(feature_cols) - 2)
        st.metric("⚠️ High-Risk Customers", f"{min(high_risk, 500):,}")
    
    st.markdown("---")
    
    # Quick Actions
    st.subheader("🚀 Quick Actions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("➕ Add Customer", use_container_width=True):
            st.session_state.current_page = 'Customers'
            st.session_state.current_tab = 1  # Add/Edit Customer tab
            st.rerun()
    
    with col2:
        if st.button("🔮 Predict Churn", use_container_width=True):
            st.session_state.current_page = 'Predictions'
            st.session_state.current_tab = 0  # Single Prediction tab
            st.rerun()
    
    with col3:
        if st.button("📤 Upload Dataset", use_container_width=True):
            st.session_state.current_page = 'Predictions'
            st.session_state.current_tab = 1  # Bulk Prediction tab
            st.rerun()
    
    st.markdown("---")
    
    # Bottom Section (Mini Insights)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Churn Distribution")
        churn_data = df['Churn'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=churn_data.index,
            values=churn_data.values,
            marker=dict(colors=['#00dd00', '#ff4444'])
        )])
        fig.update_layout(height=300, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Top Churn Factors")
        top_features = feature_importance.head(5)
        fig = go.Figure(data=[
            go.Bar(y=top_features['feature'], x=top_features['importance'], orientation='h')
        ])
        fig.update_layout(height=300, xaxis_title="Importance", yaxis_title="Feature")
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE: CUSTOMERS
# ============================================================================
elif page == "Customers":
    st.title("👥 Customer Management")
    
    tab1, tab2, tab3 = st.tabs(["Customer List", "Add/Edit Customer", "Customer Details"])
    
    # TAB 1: Customer List
    with tab1:
        st.subheader("📋 Customer List")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            search_id = st.text_input("🔍 Search by Customer ID")
        with col2:
            contract_filter = st.selectbox("Contract Type", ["All"] + df['Contract'].unique().tolist())
        with col3:
            payment_filter = st.selectbox("Payment Method", ["All"] + df['PaymentMethod'].unique().tolist())
        with col4:
            churn_filter = st.selectbox("Churn Status", ["All", "Yes", "No"])
        
        # Apply filters
        filtered_df = df.copy()
        
        if search_id:
            filtered_df = filtered_df[filtered_df['customerID'].str.contains(search_id, case=False)]
        
        if contract_filter != "All":
            filtered_df = filtered_df[filtered_df['Contract'] == contract_filter]
        
        if payment_filter != "All":
            filtered_df = filtered_df[filtered_df['PaymentMethod'] == payment_filter]
        
        if churn_filter != "All":
            filtered_df = filtered_df[filtered_df['Churn'] == churn_filter]
        
        # Display table with delete option
        display_cols = ['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'Churn']
        st.subheader(f"📊 Customer Records ({len(filtered_df)})")
        
        for idx, row in filtered_df[display_cols].iterrows():
            col1, col2, col3, col4, col5, col6 = st.columns([2, 1.5, 1.5, 1.5, 1, 0.8])
            
            with col1:
                st.write(row['customerID'])
            with col2:
                st.write(f"{row['tenure']} mo")
            with col3:
                st.write(row['Contract'])
            with col4:
                st.write(f"${row['MonthlyCharges']:.2f}")
            with col5:
                st.write(row['Churn'])
            with col6:
                if st.button("🗑️", key=f"del_{row['customerID']}", help=f"Delete {row['customerID']}"):
                    success, message = delete_customer(row['customerID'], CSV_PATH)
                    if success:
                        st.success(message)
                        st.cache_data.clear()
                        st.rerun()
                    else:
                        st.error(message)
        
        st.caption(f"Showing {len(filtered_df)} of {len(df)} customers")
    
    # TAB 2: Add/Edit Customer
    with tab2:
        st.subheader("➕ Add/Edit Customer")
        
        # Section 1: Demographics
        st.markdown("### 🧍 Demographics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with col2:
            senior_citizen = st.toggle("Senior Citizen", value=False)
        with col3:
            partner = st.selectbox("Partner", ["Yes", "No"])
        with col4:
            dependents = st.selectbox("Dependents", ["Yes", "No"])
        
        # Section 2: Account Info
        st.markdown("### 📅 Account Info")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=24)
        with col2:
            contract = st.selectbox("Contract", df['Contract'].unique().tolist())
        with col3:
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        
        # Section 3: Services
        st.markdown("### 🌐 Services")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        with col2:
            multiple_lines = st.selectbox("Multiple Lines", df['MultipleLines'].unique().tolist())
        with col3:
            internet_service = st.selectbox("Internet Service", df['InternetService'].unique().tolist())
        with col4:
            online_security = st.selectbox("Online Security", df['OnlineSecurity'].unique().tolist())
        with col5:
            online_backup = st.selectbox("Online Backup", df['OnlineBackup'].unique().tolist())
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            device_protection = st.selectbox("Device Protection", df['DeviceProtection'].unique().tolist())
        with col2:
            tech_support = st.selectbox("Tech Support", df['TechSupport'].unique().tolist())
        with col3:
            streaming_tv = st.selectbox("Streaming TV", df['StreamingTV'].unique().tolist())
        with col4:
            streaming_movies = st.selectbox("Streaming Movies", df['StreamingMovies'].unique().tolist())
        with col5:
            st.empty()
        
        # Section 4: Billing
        st.markdown("### 💳 Billing")
        col1, col2 = st.columns(2)
        
        with col1:
            monthly_charges = st.slider("Monthly Charges ($)", min_value=18.25, max_value=118.75, value=65.0, step=0.5)
        with col2:
            payment_method = st.selectbox("Payment Method", df['PaymentMethod'].unique().tolist())
        
        # Auto-calculate Total Charges
        total_charges = tenure * monthly_charges
        st.info(f"📊 Total Charges: ${total_charges:.2f} (Auto-calculated: tenure × monthly charges)")
        
        # Buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("✅ Save Customer", use_container_width=True):
                customer_data = {
                    'customerID': f"CUST_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}",
                    'gender': gender,
                    'SeniorCitizen': 1 if senior_citizen else 0,
                    'Partner': partner,
                    'Dependents': dependents,
                    'tenure': tenure,
                    'PhoneService': phone_service,
                    'MultipleLines': multiple_lines,
                    'InternetService': internet_service,
                    'OnlineSecurity': online_security,
                    'OnlineBackup': online_backup,
                    'DeviceProtection': device_protection,
                    'TechSupport': tech_support,
                    'StreamingTV': streaming_tv,
                    'StreamingMovies': streaming_movies,
                    'Contract': contract,
                    'PaperlessBilling': paperless_billing,
                    'PaymentMethod': payment_method,
                    'MonthlyCharges': monthly_charges,
                    'TotalCharges': total_charges,
                    'Churn': 'No'
                }
                
                # Save to CSV
                success, message = save_customer(customer_data, CSV_PATH)
                
                if success:
                    st.success(message)
                    # Reload data from CSV
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.error(message)
        
        with col2:
            if st.button("🔄 Reset Form", use_container_width=True):
                st.rerun()
    
    # TAB 3: Customer Details
    with tab3:
        st.subheader("👤 Customer Detail View")
        
        customer_id = st.selectbox("Select Customer", df['customerID'].unique())
        
        if customer_id:
            customer = df[df['customerID'] == customer_id].iloc[0]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Customer Information")
                st.write(f"**Customer ID:** {customer['customerID']}")
                st.write(f"**Gender:** {customer['gender']}")
                st.write(f"**Senior Citizen:** {'Yes' if int(customer['SeniorCitizen']) else 'No'}")
                st.write(f"**Partner:** {customer['Partner']}")
                st.write(f"**Dependents:** {customer['Dependents']}")
                st.write(f"**Tenure:** {int(customer['tenure'])} months")
                st.write(f"**Contract:** {customer['Contract']}")
                monthly_charge = float(customer['MonthlyCharges'])
                st.write(f"**Monthly Charges:** ${monthly_charge:.2f}")
                total_charge = float(pd.to_numeric(customer['TotalCharges'], errors='coerce')) if not pd.isna(pd.to_numeric(customer['TotalCharges'], errors='coerce')) else 0.0
                st.write(f"**Total Charges:** ${total_charge:.2f}")
                st.write(f"**Payment Method:** {customer['PaymentMethod']}")
            
            with col2:
                st.subheader("🎯 Churn Prediction")
                
                # Prepare data for prediction - convert data types properly
                customer_data = customer.drop(['customerID', 'Churn']).to_dict()
                # Ensure numeric columns are numeric
                customer_data['SeniorCitizen'] = int(customer_data['SeniorCitizen'])
                customer_data['tenure'] = int(customer_data['tenure'])
                customer_data['MonthlyCharges'] = float(customer_data['MonthlyCharges'])
                total_val = float(pd.to_numeric(customer_data['TotalCharges'], errors='coerce'))
                customer_data['TotalCharges'] = total_val if not pd.isna(total_val) else 0.0
                
                customer_processed = preprocess_input(customer_data, le_dict, feature_cols)
                
                # Get prediction
                prob = model.predict_proba(customer_processed)[0][1]
                risk_icon, risk_level, _ = get_risk_level(prob)
                
                st.markdown(f"### {risk_icon}")
                
                # Progress bar
                fig = go.Figure(data=[
                    go.Bar(x=[prob], orientation='h', marker=dict(
                        color=['#ff4444' if prob > 0.7 else '#ffaa00' if prob > 0.4 else '#00dd00']
                    ))
                ])
                fig.update_layout(
                    xaxis=dict(range=[0, 1]),
                    height=150,
                    margin=dict(l=0, r=0, t=0, b=0),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
                
                st.metric("Churn Probability", f"{prob:.1%}")
                st.metric("Risk Level", risk_level)
                st.write(f"**Current Status:** {customer['Churn']}")

# ============================================================================
# PAGE: PREDICTIONS
# ============================================================================
elif page == "Predictions":
    st.title("🤖 Churn Predictions")
    
    tab1, tab2 = st.tabs(["Single Prediction", "Bulk Prediction"])
    
    # TAB 1: Single Prediction
    with tab1:
        st.subheader("🔮 Predict Single Customer")
        
        col1, col2 = st.columns(2)
        
        # Section 1: Demographics
        st.markdown("### 🧍 Demographics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            pred_gender = st.selectbox("Gender", ["Male", "Female"], key="pred_gender")
        with col2:
            pred_senior = st.toggle("Senior Citizen", value=False, key="pred_senior")
        with col3:
            pred_partner = st.selectbox("Partner", ["Yes", "No"], key="pred_partner")
        with col4:
            pred_dependents = st.selectbox("Dependents", ["Yes", "No"], key="pred_dependents")
        
        # Section 2: Account Info
        st.markdown("### 📅 Account Info")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            pred_tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=24, key="pred_tenure")
        with col2:
            pred_contract = st.selectbox("Contract", df['Contract'].unique().tolist(), key="pred_contract")
        with col3:
            pred_paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="pred_paperless")
        
        # Section 3: Services
        st.markdown("### 🌐 Services")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            pred_phone = st.selectbox("Phone Service", ["Yes", "No"], key="pred_phone")
        with col2:
            pred_multiple_lines = st.selectbox("Multiple Lines", df['MultipleLines'].unique().tolist(), key="pred_multiple_lines")
        with col3:
            pred_internet = st.selectbox("Internet Service", df['InternetService'].unique().tolist(), key="pred_internet")
        with col4:
            pred_security = st.selectbox("Online Security", df['OnlineSecurity'].unique().tolist(), key="pred_security")
        with col5:
            pred_backup = st.selectbox("Online Backup", df['OnlineBackup'].unique().tolist(), key="pred_backup")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            pred_device = st.selectbox("Device Protection", df['DeviceProtection'].unique().tolist(), key="pred_device")
        with col2:
            pred_tech = st.selectbox("Tech Support", df['TechSupport'].unique().tolist(), key="pred_tech")
        with col3:
            pred_streaming_tv = st.selectbox("Streaming TV", df['StreamingTV'].unique().tolist(), key="pred_streaming_tv")
        with col4:
            pred_streaming_movies = st.selectbox("Streaming Movies", df['StreamingMovies'].unique().tolist(), key="pred_streaming_movies")
        with col5:
            st.empty()
        
        # Section 4: Billing
        st.markdown("### 💳 Billing")
        col1, col2 = st.columns(2)
        
        with col1:
            pred_monthly = st.slider("Monthly Charges ($)", min_value=18.25, max_value=118.75, value=65.0, step=0.5, key="pred_monthly")
        with col2:
            pred_payment = st.selectbox("Payment Method", df['PaymentMethod'].unique().tolist(), key="pred_payment")
        
        st.markdown("---")
        
        if st.button("🎯 Predict Churn", use_container_width=True):
            pred_data = {
                'gender': pred_gender,
                'SeniorCitizen': 1 if pred_senior else 0,
                'Partner': pred_partner,
                'Dependents': pred_dependents,
                'tenure': pred_tenure,
                'PhoneService': pred_phone,
                'MultipleLines': pred_multiple_lines,
                'InternetService': pred_internet,
                'OnlineSecurity': pred_security,
                'OnlineBackup': pred_backup,
                'DeviceProtection': pred_device,
                'TechSupport': pred_tech,
                'StreamingTV': pred_streaming_tv,
                'StreamingMovies': pred_streaming_movies,
                'Contract': pred_contract,
                'PaperlessBilling': pred_paperless,
                'PaymentMethod': pred_payment,
                'MonthlyCharges': pred_monthly,
                'TotalCharges': pred_tenure * pred_monthly
            }
            
            pred_processed = preprocess_input(pred_data, le_dict, feature_cols)
            pred_prob = model.predict_proba(pred_processed)[0][1]
            risk_icon, risk_level, _ = get_risk_level(pred_prob)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Prediction Output")
                st.metric("Prediction", "Will Churn" if pred_prob > 0.5 else "Will Not Churn")
                st.metric("Probability", f"{pred_prob:.1%}")
            
            with col2:
                st.subheader("🎯 Risk Assessment")
                st.markdown(f"### {risk_icon}")
                
                fig = go.Figure(data=[
                    go.Bar(x=[pred_prob], orientation='h', marker=dict(
                        color=['#ff4444' if pred_prob > 0.7 else '#ffaa00' if pred_prob > 0.4 else '#00dd00']
                    ))
                ])
                fig.update_layout(
                    xaxis=dict(range=[0, 1]),
                    height=200,
                    margin=dict(l=0, r=0, t=0, b=0),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # TAB 2: Bulk Prediction
    with tab2:
        st.subheader("📤 Bulk Prediction")
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file:
            bulk_df = pd.read_csv(uploaded_file)
            
            st.subheader("📋 Preview")
            st.dataframe(bulk_df.head(), use_container_width=True)
            
            if st.button("🚀 Run Predictions", use_container_width=True):
                # Run batch predictions
                predictions, probabilities, risk_levels = batch_predict(bulk_df, model, le_dict, feature_cols)
                
                # Prepare results
                results_df = bulk_df.copy()
                results_df['Churn_Probability'] = probabilities
                results_df['Prediction'] = ['Will Churn' if p > 0.5 else 'Wont Churn' for p in predictions]
                results_df['Risk_Level'] = risk_levels
                
                st.subheader("✅ Prediction Results")
                st.dataframe(results_df[['customerID', 'Churn_Probability', 'Prediction', 'Risk_Level']], use_container_width=True)
                
                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )
                
                # Summary stats
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Predictions", len(results_df))
                with col2:
                    st.metric("High Risk", (results_df['Risk_Level'] == 'High').sum())
                with col3:
                    st.metric("Medium Risk", (results_df['Risk_Level'] == 'Medium').sum())
                with col4:
                    st.metric("Low Risk", (results_df['Risk_Level'] == 'Low').sum())

# ============================================================================
# PAGE: ANALYTICS
# ============================================================================
elif page == "Analytics":
    st.title("📊 Analytics Dashboard")
    
    # Top Filters
    st.subheader("🔧 Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        contract_filter = st.multiselect("Contract Type", df['Contract'].unique(), default=df['Contract'].unique().tolist())
    with col2:
        internet_filter = st.multiselect("Internet Service", df['InternetService'].unique(), default=df['InternetService'].unique().tolist())
    with col3:
        payment_filter = st.multiselect("Payment Method", df['PaymentMethod'].unique(), default=df['PaymentMethod'].unique().tolist())
    
    # Apply filters
    filtered_analytics = df[
        (df['Contract'].isin(contract_filter)) &
        (df['InternetService'].isin(internet_filter)) &
        (df['PaymentMethod'].isin(payment_filter))
    ]
    
    st.markdown("---")
    
    # Charts Section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Churn Distribution")
        churn_data = filtered_analytics['Churn'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=churn_data.index,
            values=churn_data.values,
            marker=dict(colors=['#00dd00', '#ff4444'])
        )])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Churn vs Contract Type")
        churn_contract = filtered_analytics.groupby(['Contract', 'Churn']).size().unstack(fill_value=0)
        fig = go.Figure(data=[
            go.Bar(name='No', x=churn_contract.index, y=churn_contract['No'], marker=dict(color='#00dd00')),
            go.Bar(name='Yes', x=churn_contract.index, y=churn_contract['Yes'], marker=dict(color='#ff4444'))
        ])
        fig.update_layout(barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Monthly Charges vs Churn")
        fig = px.scatter(filtered_analytics, x='MonthlyCharges', y='tenure', color='Churn',
                        color_discrete_map={'Yes': '#ff4444', 'No': '#00dd00'},
                        size='MonthlyCharges', hover_data=['customerID'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📅 Tenure vs Churn")
        tenure_churn = filtered_analytics.groupby('tenure')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
        fig = go.Figure(data=[
            go.Scatter(x=tenure_churn.index, y=tenure_churn.values, mode='lines+markers')
        ])
        fig.update_layout(xaxis_title='Tenure (months)', yaxis_title='Churn Rate (%)', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Insights Panel
    st.subheader("📌 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Month-to-month churn rate
        mtm_churn = filtered_analytics[filtered_analytics['Contract'] == 'Month-to-month']['Churn'].value_counts(normalize=True).get('Yes', 0) * 100
        st.write(f"📊 **Month-to-month contracts** have the highest churn rate at **{mtm_churn:.1f}%**")
    
    with col2:
        # High charges correlation
        high_charges = filtered_analytics[filtered_analytics['MonthlyCharges'] > 80]['Churn'].value_counts(normalize=True).get('Yes', 0) * 100
        st.write(f"💰 **High monthly charges** (>$80) correlate with **{high_charges:.1f}% churn rate**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Short tenure
        short_tenure = filtered_analytics[filtered_analytics['tenure'] < 6]['Churn'].value_counts(normalize=True).get('Yes', 0) * 100
        st.write(f"⚠️ **New customers** (<6 months) have **{short_tenure:.1f}% churn rate**")
    
    with col2:
        # Long tenure
        long_tenure = filtered_analytics[filtered_analytics['tenure'] > 48]['Churn'].value_counts(normalize=True).get('Yes', 0) * 100
        st.write(f"✅ **Loyal customers** (>48 months) have only **{long_tenure:.1f}% churn rate**")

# ============================================================================
# PAGE: MODEL INFO
# ============================================================================
elif page == "Model Info":
    st.title("📘 Model Information")
    
    col1, col2 = st.columns(2)
    
    # Model Overview
    with col1:
        st.subheader("🤖 Model Overview")
        st.write(f"**Algorithm:** Gradient Boosting Classifier")
        st.write(f"**Dataset Size:** {metrics['dataset_size']:,} customers")
        st.write(f"**Features:** {len(feature_cols)} attributes")
        st.write(f"**Training Method:** 80-20 Train-Test Split")
    
    # Performance Metrics
    with col2:
        st.subheader("📊 Performance Metrics")
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        st.metric("Precision", f"{metrics['precision']:.1%}")
        st.metric("Recall", f"{metrics['recall']:.1%}")
        st.metric("F1-Score", f"{metrics['f1']:.1%}")
    
    st.markdown("---")
    
    # Confusion Matrix
    st.subheader("🎯 Confusion Matrix")
    
    cm = metrics['confusion_matrix']
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['No Churn', 'Churn'],
        y=['No Churn', 'Churn'],
        text=cm,
        texttemplate='%{text}',
        colorscale='Blues'
    ))
    fig.update_layout(title='Confusion Matrix', height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Feature Importance
    st.subheader("🎯 Feature Importance")
    
    top_10_features = feature_importance.head(10)
    fig = go.Figure(data=[
        go.Bar(y=top_10_features['feature'], x=top_10_features['importance'], orientation='h', marker=dict(color='#1f77b4'))
    ])
    fig.update_layout(xaxis_title="Importance Score", yaxis_title="Feature", height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Explanation
    st.subheader("📖 Explanation")
    st.write("""
    ### How the Model Works
    
    This churn prediction model uses **Gradient Boosting**, an advanced machine learning algorithm that:
    
    - **Learns from patterns** in your customer data (7,043 customers)
    - **Identifies key behaviors** that lead to churn (tenure < 6 months, high charges, month-to-month contract)
    - **Assigns probability scores** indicating likelihood of churn (0-100%)
    - **Enables proactive intervention** to retain at-risk customers
    
    ### Key Drivers
    
    1. **Contract Type** - Month-to-month contracts have higher churn
    2. **Tenure** - Newer customers are at higher risk
    3. **Monthly Charges** - High charges correlate with churn
    4. **Internet Service** - Type of connection affects retention
    5. **Tech Support** - Having support services reduces churn
    
    ### Use Cases
    
    ✅ **Identify High-Risk Customers** - Prioritize retention efforts\n
    ✅ **Personalize Offers** - Target retention incentives\n
    ✅ **Improve Operations** - Identify pain points\n
    ✅ **Resource Planning** - Allocate support efficiently\n
    """)

st.markdown("---")
st.markdown("<div style='text-align: center; color: gray; margin-top: 30px;'><small>Customer Churn Prediction Platform © 2024 | Powered by Streamlit & ML</small></div>", unsafe_allow_html=True)