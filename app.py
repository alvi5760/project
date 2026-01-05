import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from lime.lime_tabular import LimeTabularExplainer
import shap
import time

# Page configuration
st.set_page_config(
    page_title="CKD Risk Prediction System",
    page_icon="🏥",
    layout="wide"
)

# Title and description
st.title("🏥 Chronic Kidney Disease Prediction System")
st.markdown("""
This application predicts the risk level of Chronic Kidney Disease (CKD) using machine learning.
Upload a CSV file with patient data to get predictions and explainable AI insights.
""")

# Class names mapping
class_names = {
    0: 'No_ckd',
    1: 'Low_Risk_ckd',
    2: 'Moderate_Risk_ckd',
    3: 'High_Risk_ckd',
    4: 'Severe_Disease_ckd'
}

# Selected 25 features used in training
selected_features = [
    'Age of the patient', 'Specific gravity of urine', 'Sugar in urine',
    'Red blood cells in urine', 'Pus cells in urine', 'Bacteria in urine',
    'Blood urea (mg/dl)', 'Serum creatinine (mg/dl)', 'Potassium level (mEq/L)',
    'Hemoglobin level (gms)', 'White blood cell count (cells/cumm)',
    'Hypertension (yes/no)', 'Diabetes mellitus (yes/no)',
    'Coronary artery disease (yes/no)', 'Appetite (good/poor)', 'Anemia (yes/no)',
    'Estimated Glomerular Filtration Rate (eGFR)', 'Serum albumin level',
    'Cholesterol level', 'Parathyroid hormone (PTH) level',
    'Serum phosphate level', 'Family history of chronic kidney disease',
    'Duration of diabetes mellitus (years)', 'Cystatin C level',
    'Urinary sediment microscopy results'
]

# Expected columns (42 features, no classification column)
expected_columns = [
    'Age of the patient', 'Blood pressure (mm/Hg)', 'Specific gravity of urine',
    'Albumin in urine', 'Sugar in urine', 'Red blood cells in urine',
    'Pus cells in urine', 'Pus cell clumps in urine', 'Bacteria in urine',
    'Random blood glucose level (mg/dl)', 'Blood urea (mg/dl)',
    'Serum creatinine (mg/dl)', 'Sodium level (mEq/L)', 'Potassium level (mEq/L)',
    'Hemoglobin level (gms)', 'Packed cell volume (%)',
    'White blood cell count (cells/cumm)', 'Red blood cell count (millions/cumm)',
    'Hypertension (yes/no)', 'Diabetes mellitus (yes/no)',
    'Coronary artery disease (yes/no)', 'Appetite (good/poor)',
    'Pedal edema (yes/no)', 'Anemia (yes/no)',
    'Estimated Glomerular Filtration Rate (eGFR)',
    'Urine protein-to-creatinine ratio', 'Urine output (ml/day)',
    'Serum albumin level', 'Cholesterol level', 'Parathyroid hormone (PTH) level',
    'Serum calcium level', 'Serum phosphate level',
    'Family history of chronic kidney disease', 'Smoking status',
    'Body Mass Index (BMI)', 'Physical activity level',
    'Duration of diabetes mellitus (years)', 'Duration of hypertension (years)',
    'Cystatin C level', 'Urinary sediment microscopy results',
    'C-reactive protein (CRP) level', 'Interleukin-6 (IL-6) level'
]

@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    model_files = {
        'Random Forest': 'random_forest_model_tuned.pkl',
        'XGBoost': 'xgboost_model.pkl',
        'Decision Tree': 'decision_tree_model.pkl'
    }
    
    available_models = []
    errors = []
    
    for model_name, file_path in model_files.items():
        try:
            models[model_name] = joblib.load(file_path)
            available_models.append(model_name)
        except FileNotFoundError:
            errors.append(f"{model_name}: File '{file_path}' not found")
        except ModuleNotFoundError as e:
            errors.append(f"{model_name}: Missing library - {str(e)}")
        except Exception as e:
            errors.append(f"{model_name}: {str(e)}")
    
    if not models:
        st.error("❌ No models could be loaded!")
        for error in errors:
            st.error(f"  • {error}")
        st.info("💡 Please ensure at least one model file is available and all required libraries are installed.")
        st.code("pip install xgboost scikit-learn", language="bash")
        st.stop()
    
    if errors:
        st.warning("⚠️ Some models could not be loaded:")
        for error in errors:
            st.warning(f"  • {error}")
    
    return models, available_models

def preprocess_data(df):
    """Apply same preprocessing as training (without oversampling)"""
    
    # 1. Handle missing values
    numerical_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    # Fill numerical with mean
    if not numerical_cols.empty:
        numerical_means = df[numerical_cols].mean()
        df[numerical_cols] = df[numerical_cols].fillna(numerical_means)
    
    # Fill categorical with mode
    if not categorical_cols.empty:
        for col in categorical_cols:
            col_mode = df[col].mode()[0] if not df[col].mode().empty else 'unknown'
            df[col] = df[col].fillna(col_mode)
    
    # 2. Handle outliers using IQR method
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    
    for col in numeric_cols:
        median_value = df[col].median()
        lower_bound = Q1[col] - 1.5 * IQR[col]
        upper_bound = Q3[col] + 1.5 * IQR[col]
        df[col] = np.where(
            (df[col] < lower_bound) | (df[col] > upper_bound),
            median_value,
            df[col]
        )
    
    # 3. Label encoding for categorical columns
    le = LabelEncoder()
    cat_cols = [col for col in df.columns if df[col].dtype == 'object']
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    
    return df

def create_sample_csv():
    """Create a sample CSV template for download"""
    sample_data = {col: [0] for col in expected_columns}
    sample_df = pd.DataFrame(sample_data)
    return sample_df.to_csv(index=False)

# Sidebar
with st.sidebar:
    st.header("📋 Instructions")
    st.markdown("""
    1. **Download** the sample CSV template
    2. **Fill** with patient data (42 columns)
    3. **Upload** the completed CSV
    4. **View** predictions and explanations
    """)
    
    # Download sample template
    st.download_button(
        label="📥 Download Sample CSV Template",
        data=create_sample_csv(),
        file_name="ckd_template.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    st.markdown("### Required Columns (42)")
    st.markdown("The CSV should contain all 42 features (no classification column)")

# Main content
st.header("📤 Upload Patient Data")

uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

if uploaded_file is not None:
    try:
        # Load data
        df_raw = pd.read_csv(uploaded_file)
        
        st.success(f"✅ File uploaded successfully! Found {len(df_raw)} patients.")
        
        # Validate columns
        missing_cols = set(expected_columns) - set(df_raw.columns)
        extra_cols = set(df_raw.columns) - set(expected_columns)
        
        if missing_cols:
            st.error(f"❌ Missing columns: {missing_cols}")
            st.stop()
        
        if extra_cols:
            st.warning(f"⚠️ Extra columns found (will be ignored): {extra_cols}")
            df_raw = df_raw[expected_columns]
        
        # Show raw data
        with st.expander("📊 View Raw Data"):
            st.dataframe(df_raw)
        
        # Preprocess data
        with st.spinner("⚙️ Preprocessing data..."):
            df_processed = preprocess_data(df_raw.copy())
            
            # Select the 25 features
            X_test = df_processed[selected_features]
            
            # Scale features
            scaler = MinMaxScaler()
            X_test_scaled = scaler.fit_transform(X_test)
        
        st.success("✅ Preprocessing completed!")
        
        # Model selection
        st.header("🤖 Select Model for Prediction")
        
        # Load models and get available ones
        models, available_models = load_models()
        
        if len(available_models) == 1:
            selected_model_name = available_models[0]
            st.info(f"ℹ️ Using {selected_model_name} (only available model)")
        else:
            # Create help text with model accuracies
            help_text = "Model accuracies: Random Forest (97.9%), XGBoost (96.4%), Decision Tree (89.5%)"
            selected_model_name = st.selectbox(
                "Choose a machine learning model:",
                available_models,
                help=help_text
            )
        
        # Make predictions with selected model
        with st.spinner(f"🔮 Making predictions using {selected_model_name}..."):
            model = models[selected_model_name]
            predictions = model.predict(X_test_scaled)
            probabilities = model.predict_proba(X_test_scaled)
        
        # Create results dataframe
        results_df = df_raw.copy()
        results_df['Predicted_Risk'] = [class_names[pred] for pred in predictions]
        results_df['Confidence'] = [f"{max(prob)*100:.2f}%" for prob in probabilities]
        
        # Add probability columns
        for i, class_name in class_names.items():
            results_df[f'Prob_{class_name}'] = probabilities[:, i]
        
        # Display results
        st.header(f"📊 Prediction Results ({selected_model_name})")
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Patients", len(results_df))
        with col2:
            high_risk = sum(predictions >= 3)
            st.metric("High/Severe Risk", high_risk)
        with col3:
            low_risk = sum(predictions == 1)
            st.metric("Low Risk", low_risk)
        with col4:
            no_disease = sum(predictions == 0)
            st.metric("No Disease", no_disease)
        
        # Results table
        st.subheader("📋 Detailed Results")
        st.dataframe(results_df, use_container_width=True)
        
        # Download results
        csv_results = results_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv_results,
            file_name="ckd_predictions.csv",
            mime="text/csv"
        )
        
        # Visualization
        st.subheader("📈 Risk Distribution")
        
        # Create separate metrics for each class
        st.markdown("#### Risk Level Breakdown")
        cols = st.columns(5)
        
        for i, (class_id, class_name) in enumerate(class_names.items()):
            count = sum(predictions == class_id)
            percentage = (count / len(predictions)) * 100
            with cols[i]:
                st.metric(
                    label=class_name.replace('_', ' '),
                    value=count,
                    delta=f"{percentage:.1f}%"
                )
        
        # Visualizations
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Bar chart - ensure all classes are shown
        risk_counts = pd.Series([sum(predictions == i) for i in range(5)], 
                               index=[class_names[i] for i in range(5)])
        
        # Professional color palette (from green to dark red based on severity)
        colors = ['#4CAF50', '#FFC107', '#FF9800', '#FF5722', '#D32F2F']
        
        risk_counts.plot(kind='bar', ax=ax1, color=colors, edgecolor='black', linewidth=1.5, alpha=0.85)
        ax1.set_title('Patient Disease Distribution', fontsize=15, fontweight='bold', pad=20)
        ax1.set_xlabel('Disease', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Number of Patients', fontsize=13, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45, labelsize=11)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_facecolor('#f8f9fa')
        
        # Add count labels on bars
        for i, (idx, val) in enumerate(risk_counts.items()):
            ax1.text(i, val + max(risk_counts) * 0.02, str(val), 
                    ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        # Donut chart (better than pie for readability)
        # Filter out zero values to avoid clutter
        non_zero_counts = risk_counts[risk_counts > 0]
        non_zero_colors = [colors[i] for i in range(5) if risk_counts[i] > 0]
        non_zero_labels = [class_names[i] for i in range(5) if risk_counts[i] > 0]
        
        wedges, texts, autotexts = ax2.pie(
            non_zero_counts.values, 
            labels=None,  # No direct labels
            autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100.*sum(non_zero_counts)):d})' if pct > 0 else '',
            startangle=90,
            colors=non_zero_colors,
            pctdistance=0.75,
            wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),  # Donut effect
            textprops={'fontsize': 10, 'fontweight': 'bold', 'color': 'white'}
        )
        
        ax2.set_title('Risk Level Distribution', fontsize=15, fontweight='bold', pad=20)
        
        # Add legend with counts
        legend_labels = [f'{label}: {count}' for label, count in zip(non_zero_labels, non_zero_counts)]
        ax2.legend(
            legend_labels,
            loc='center left',
            bbox_to_anchor=(1.05, 0.5),
            fontsize=11,
            frameon=True,
            shadow=True,
            fancybox=True,
            title='Risk Categories',
            title_fontsize=12
        )
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        # XAI Section
        st.header("🔍 Explainable AI (XAI)")
        st.markdown("Select patients to view detailed explanations for their predictions")
        
        # Patient selector
        patient_indices = st.multiselect(
            "Select patient indices for explanation",
            options=list(range(len(df_raw))),
            default=list(range(min(1, len(df_raw)))),
            max_selections=1
        )
        
        if patient_indices:
            tab1, tab2 = st.tabs(["🔬 LIME Explanations", "📊 SHAP Explanations"])
            
            with tab1:
                st.subheader("LIME - Local Interpretable Model-agnostic Explanations")
                
                with st.spinner("Generating LIME explanations..."):
                    # Create LIME explainer
                    lime_explainer = LimeTabularExplainer(
                        X_test_scaled,
                        feature_names=selected_features,
                        class_names=list(class_names.values()),
                        discretize_continuous=True,
                        mode='classification'
                    )
                    
                    for idx in patient_indices:
                        st.markdown(f"### Patient {idx}")
                        
                        instance = X_test_scaled[idx]
                        true_pred = predictions[idx]
                        pred_proba = probabilities[idx]
                        
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.markdown("**Prediction Details:**")
                            st.write(f"**Predicted Risk:** {class_names[true_pred]}")
                            st.write(f"**Confidence:** {max(pred_proba)*100:.2f}%")
                            
                            st.markdown("**Class Probabilities:**")
                            for i, prob in enumerate(pred_proba):
                                st.write(f"{class_names[i]}: {prob*100:.2f}%")
                        
                        with col2:
                            # Generate LIME explanation
                            exp = lime_explainer.explain_instance(
                                instance,
                                model.predict_proba,
                                num_features=10
                            )
                            
                            st.markdown("**Top 10 Feature Contributions:**")
                            explanation_list = exp.as_list()
                            
                            # Create dataframe for better display
                            exp_df = pd.DataFrame(explanation_list, columns=['Feature', 'Contribution'])
                            exp_df['Contribution'] = exp_df['Contribution'].apply(lambda x: f"{x:+.4f}")
                            st.dataframe(exp_df, use_container_width=True)
                            
                            # Plot LIME explanation
                            fig = exp.as_pyplot_figure()
                            st.pyplot(fig)
                            plt.close()
                        
                        st.markdown("---")
            
            with tab2:
                st.subheader("SHAP - SHapley Additive exPlanations")
                
                with st.spinner("Generating SHAP explanations (this may take a moment)..."):
                    # Create SHAP explainer
                    explainer_shap = shap.TreeExplainer(model)
                    
                    # Calculate SHAP values for selected patients
                    selected_data = X_test_scaled[patient_indices]
                    shap_values = explainer_shap.shap_values(selected_data)
                    
                    # Check if shap_values is a list (one array per class) or 3D array
                    if isinstance(shap_values, list):
                        # It's a list of arrays, one per class
                        st.markdown("### Feature Importance Summary (All Classes)")
                        
                        # Create a figure with proper size
                        fig = plt.figure(figsize=(12, 10))
                        
                        # Summary plot for all classes
                        shap.summary_plot(
                            shap_values,
                            selected_data,
                            feature_names=selected_features,
                            class_names=list(class_names.values()),
                            show=False,
                            plot_size=(12, 10)
                        )
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                        
                    else:
                        # It's a 3D array: (samples, features, classes)
                        st.markdown("### Feature Importance Summary (All Classes)")
                        
                        # For multiclass, we need to handle it differently
                        fig = plt.figure(figsize=(12, 10))
                        
                        # Plot summary for each class
                        for class_idx in range(shap_values.shape[2]):
                            class_shap = shap_values[:, :, class_idx]
                            
                            plt.subplot(3, 2, class_idx + 1)
                            
                            # Get feature importance (mean absolute SHAP)
                            feature_importance = np.abs(class_shap).mean(axis=0)
                            sorted_idx = np.argsort(feature_importance)[::-1][:15]
                            
                            plt.barh(
                                range(len(sorted_idx)),
                                feature_importance[sorted_idx],
                                color='steelblue'
                            )
                            plt.yticks(
                                range(len(sorted_idx)),
                                [selected_features[i] for i in sorted_idx],
                                fontsize=8
                            )
                            plt.xlabel('Mean |SHAP value|', fontsize=9)
                            plt.title(f'{class_names[class_idx]}', fontsize=10, fontweight='bold')
                            plt.gca().invert_yaxis()
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    
                    # Individual waterfall plots
                    st.markdown("### Individual Patient Explanations")
                    
                    for i, idx in enumerate(patient_indices):
                        st.markdown(f"#### Patient {idx}")
                        
                        predicted_class = predictions[idx]
                        
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.markdown("**Prediction:**")
                            st.write(f"**Risk Level:** {class_names[predicted_class]}")
                            st.write(f"**Confidence:** {max(probabilities[idx])*100:.2f}%")
                        
                        with col2:
                            # Waterfall plot
                            if isinstance(shap_values, list):
                                fig, ax = plt.subplots(figsize=(10, 6))
                                shap.waterfall_plot(
                                    shap.Explanation(
                                        values=shap_values[predicted_class][i],
                                        base_values=explainer_shap.expected_value[predicted_class],
                                        data=selected_data[i],
                                        feature_names=selected_features
                                    ),
                                    show=False
                                )
                                st.pyplot(fig)
                                plt.close()
                            else:
                                fig, ax = plt.subplots(figsize=(10, 6))
                                shap.waterfall_plot(
                                    shap.Explanation(
                                        values=shap_values[i, :, predicted_class],
                                        base_values=explainer_shap.expected_value[predicted_class],
                                        data=selected_data[i],
                                        feature_names=selected_features
                                    ),
                                    show=False
                                )
                                st.pyplot(fig)
                                plt.close()
                        
                        st.markdown("---")
        
        st.success("✅ Analysis completed!")
        
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")
        st.exception(e)

else:
    st.info("👆 Please upload a CSV file to begin analysis")
    
    # Display example format
    st.subheader("📝 Expected CSV Format")
    st.markdown("Your CSV should have **42 columns** with the following names:")
    
    # Display in a nice format
    cols_df = pd.DataFrame({'Column Name': expected_columns})
    st.dataframe(cols_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🏥 CKD Risk Prediction System | Powered by Machine Learning Model</p>
    <p>⚠️ This is a research tool. Always consult healthcare professionals for medical decisions.</p>
</div>
""", unsafe_allow_html=True)