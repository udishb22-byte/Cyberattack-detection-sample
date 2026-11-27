
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Cyberattack Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Cyberattack Detection Using Machine Learning")

st.markdown(
    "**Prototype Demo** | NSL-KDD Dataset Analysis "
    "(Random Forest & Logistic Regression)"
)


# =====================================================
# 2. GENERATE SAMPLE NETWORK DATA
# =====================================================

@st.cache_data
def generate_sample_nsl_kdd(rows=500):

    np.random.seed(42)

    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'private', 'domain_u', 'smtp', 'ftp_data']
    flags = ['SF', 'S0', 'REJ', 'RSTR']

    data = {
        'duration': np.random.randint(0, 500, rows),
        'protocol_type': np.random.choice(protocols, rows),
        'service': np.random.choice(services, rows),
        'flag': np.random.choice(flags, rows),
        'src_bytes': np.random.randint(0, 10000, rows),
        'dst_bytes': np.random.randint(0, 10000, rows),
        'count': np.random.randint(1, 300, rows),
        'srv_count': np.random.randint(1, 300, rows),
    }

    df = pd.DataFrame(data)

    # Generate traffic labels

    df['label'] = np.where(
        (df['flag'] == 'S0') |
        (df['count'] > 200) |
        (df['src_bytes'] > 8500),
        'Attack',
        'Normal'
    )

    return df


df = generate_sample_nsl_kdd()


# =====================================================
# 3. DATA PREPROCESSING AND MODEL TRAINING
# =====================================================

@st.cache_resource
def train_models(data):

    X = data.drop('label', axis=1)

    y = data['label'].map({
        'Normal': 0,
        'Attack': 1
    })

    cat_cols = [
        'protocol_type',
        'service',
        'flag'
    ]

    num_cols = [
        'duration',
        'src_bytes',
        'dst_bytes',
        'count',
        'srv_count'
    ]

    # Preprocessing pipeline

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Random Forest Classifier

    rf_model = Pipeline([
        ('prep', preprocessor),
        ('clf', RandomForestClassifier(
            n_estimators=50,
            random_state=42
        ))
    ])

    rf_model.fit(X_train, y_train)

    rf_predictions = rf_model.predict(X_test)

    rf_acc = accuracy_score(
        y_test,
        rf_predictions
    )

    # Logistic Regression Classifier

    lr_model = Pipeline([
        ('prep', preprocessor),
        ('clf', LogisticRegression())
    ])

    lr_model.fit(X_train, y_train)

    lr_predictions = lr_model.predict(X_test)

    lr_acc = accuracy_score(
        y_test,
        lr_predictions
    )

    return rf_model, lr_model, rf_acc, lr_acc


rf_model, lr_model, rf_acc, lr_acc = train_models(df)


# =====================================================
# 4. SIDEBAR SETTINGS
# =====================================================

st.sidebar.header("⚙️ Settings")

selected_model_name = st.sidebar.selectbox(
    "Select ML Algorithm",
    [
        "Random Forest",
        "Logistic Regression"
    ]
)

model = (
    rf_model
    if selected_model_name == "Random Forest"
    else lr_model
)


# =====================================================
# 5. APPLICATION TABS
# =====================================================

tab1, tab2, tab3 = st.tabs([
    "📊 Model Performance",
    "🔍 Live Attack Detection",
    "📈 Traffic Visualizations"
])


# =====================================================
# TAB 1: MODEL PERFORMANCE
# =====================================================

with tab1:

    st.subheader("Model Accuracy Comparison")

    col1, col2 = st.columns(2)

    col1.metric(
        "Random Forest Accuracy",
        f"{rf_acc * 100:.2f}%"
    )

    col2.metric(
        "Logistic Regression Accuracy",
        f"{lr_acc * 100:.2f}%"
    )

    st.info(
        "Random Forest and Logistic Regression are "
        "compared for classifying network traffic."
    )


# =====================================================
# TAB 2: LIVE ATTACK DETECTION
# =====================================================

with tab2:

    st.subheader("Upload Network Traffic CSV or Test Sample")

    # Generate sample CSV

    sample_test = df.drop(
        'label',
        axis=1
    ).head(15)

    csv_data = sample_test.to_csv(
        index=False
    ).encode('utf-8')

    st.download_button(
        "📥 Download Sample Test CSV",
        data=csv_data,
        file_name="sample_traffic.csv",
        mime="text/csv"
    )

    # Upload CSV

    uploaded_file = st.file_uploader(
        "Upload Network Records (CSV)",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            # Validate input columns

            required_columns = [
                'duration',
                'protocol_type',
                'service',
                'flag',
                'src_bytes',
                'dst_bytes',
                'count',
                'srv_count'
            ]

            missing_columns = [
                col for col in required_columns
                if col not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:

                preds = model.predict(input_df)

                input_df['Prediction'] = [
                    '🚨 Attack' if p == 1 else '✅ Normal'
                    for p in preds
                ]

                st.success("Traffic analysis completed!")

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    else:

        st.write(
            "Showing preview using default sample records:"
        )

        input_df = sample_test.copy()

        preds = model.predict(input_df)

        input_df['Prediction'] = [
            '🚨 Attack' if p == 1 else '✅ Normal'
            for p in preds
        ]

        st.dataframe(
            input_df,
            use_container_width=True
        )


# =====================================================
# TAB 3: TRAFFIC VISUALIZATIONS
# =====================================================

with tab3:

    st.subheader("Network Traffic Analysis")

    col1, col2 = st.columns(2)

    # -----------------------------------------------
    # Visualization 1: Protocol Distribution
    # -----------------------------------------------

    with col1:

        fig, ax = plt.subplots()

        sns.countplot(
            data=df,
            x='protocol_type',
            hue='label',
            palette='Set2',
            ax=ax
        )

        ax.set_title(
            "Normal vs Attack by Protocol Type"
        )

        ax.set_xlabel("Protocol Type")
        ax.set_ylabel("Number of Records")

        st.pyplot(fig)

        plt.close(fig)

    # -----------------------------------------------
    # Visualization 2: Traffic Distribution
    # -----------------------------------------------

    with col2:

        fig2, ax2 = plt.subplots()

        label_counts = df['label'].value_counts()

        # Convert Pandas data into compatible types

        pie_values = np.asarray(
            label_counts.to_numpy(),
            dtype=float
        )

        pie_labels = (
            label_counts.index
            .astype(str)
            .tolist()
        )

        # Matplotlib Pie Chart

        ax2.pie(
            pie_values,
            labels=pie_labels,
            autopct='%1.1f%%',
            colors=['#66b3ff', '#ff9999']
        )

        ax2.set_ylabel("")

        ax2.set_title(
            "Overall Traffic Distribution"
        )

        st.pyplot(fig2)

        plt.close(fig2)


# =====================================================
# 6. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Cyberattack Detection Using Machine Learning | "
    "Academic Prototype"
)
