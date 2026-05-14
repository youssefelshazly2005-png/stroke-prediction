import os
import joblib
import pandas as pd
import streamlit as st

# Optional interactive charts.
# The app still works without Plotly, but charts will be simpler.
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ModuleNotFoundError:
    PLOTLY_AVAILABLE = False


st.set_page_config(page_title="Stroke Prediction App", page_icon="🧠", layout="wide")

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "stroke_random_forest_model.joblib")
COLUMNS_PATH = os.path.join(BASE_DIR, "model_columns.joblib")
DEFAULT_DATA_PATHS = [
    os.path.join(BASE_DIR, "healthcare-dataset-stroke-data_manipulated.csv"),
    os.path.join(BASE_DIR, "healthcare-dataset-stroke-data.csv"),
    os.path.join(BASE_DIR, "stroke_data.csv"),
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
    return model, model_columns


@st.cache_data
def load_csv(path_or_file):
    return pd.read_csv(path_or_file)


def find_default_dataset():
    for path in DEFAULT_DATA_PATHS:
        if os.path.exists(path):
            return path
    return None


def clean_dataset(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Keep the app compatible with both spellings used in the notebook/app.
    if "Residence_type" not in df.columns and "residence_type" in df.columns:
        df = df.rename(columns={"residence_type": "Residence_type"})

    return df


def make_input_dataframe(
    gender,
    age,
    hypertension,
    heart_disease,
    ever_married,
    work_type,
    residence_type,
    avg_glucose_level,
    bmi,
    smoking_status,
):
    return pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }])


def encode_input(input_data, model_columns):
    input_encoded = pd.get_dummies(input_data, drop_first=True)
    return input_encoded.reindex(columns=model_columns, fill_value=0)


def friendly_feature_name(feature):
    replacements = {
        "avg_glucose_level": "Avg glucose level",
        "heart_disease": "Heart disease",
        "Residence_type": "Residence type",
        "smoking_status": "Smoking status",
        "ever_married": "Ever married",
        "_": " ",
    }
    name = feature
    for old, new in replacements.items():
        name = name.replace(old, new)
    return name.strip().title()


def show_probability_visual(probability):
    st.metric("Predicted Stroke Probability", f"{probability * 100:.2f}%")

    if PLOTLY_AVAILABLE:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Stroke Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"thickness": 0.25},
                "steps": [
                    {"range": [0, 20]},
                    {"range": [20, 50]},
                    {"range": [50, 100]},
                ],
            },
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.progress(min(max(probability, 0), 1))


def show_patient_profile(input_data):
    st.subheader("Patient Input Profile")

    profile = pd.DataFrame({
        "Feature": ["Age", "Avg Glucose Level", "BMI", "Hypertension", "Heart Disease"],
        "Value": [
            float(input_data.loc[0, "age"]),
            float(input_data.loc[0, "avg_glucose_level"]),
            float(input_data.loc[0, "bmi"]),
            int(input_data.loc[0, "hypertension"]),
            int(input_data.loc[0, "heart_disease"]),
        ],
    })

    if PLOTLY_AVAILABLE:
        fig = px.bar(profile, x="Feature", y="Value", text="Value", title="Current Patient Values")
        fig.update_traces(textposition="outside")
        fig.update_layout(height=380, yaxis_title="Value", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(profile.set_index("Feature"))

    with st.expander("Input row used by the model"):
        st.dataframe(input_data, use_container_width=True)


def show_feature_importance(model, model_columns):
    st.subheader("Model Feature Importance")

    if not hasattr(model, "feature_importances_"):
        st.info("Feature importance is only available for tree-based models like Random Forest.")
        return

    importance_df = pd.DataFrame({
        "Feature": model_columns,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    importance_df["Feature"] = importance_df["Feature"].apply(friendly_feature_name)

    top_n = st.slider("Number of top features", min_value=5, max_value=min(25, len(importance_df)), value=min(10, len(importance_df)))
    top_features = importance_df.head(top_n).sort_values("Importance", ascending=True)

    if PLOTLY_AVAILABLE:
        fig = px.bar(
            top_features,
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Top {top_n} Random Forest Features",
        )
        fig.update_layout(height=500, yaxis_title="", xaxis_title="Importance")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(top_features.set_index("Feature"))

    with st.expander("Full feature importance table"):
        st.dataframe(importance_df, use_container_width=True)


def show_static_assets():
    st.subheader("Saved Project Images")

    assets_dir = os.path.join(BASE_DIR, "assets")
    image_specs = [
        ("stroke_distribution.png", "Stroke Class Distribution"),
        ("feature_importance.png", "Random Forest Feature Importance"),
        ("confusion_matrix_random_forest.png", "Random Forest Confusion Matrix"),
        ("confusion_matrix_logistic_regression.png", "Logistic Regression Confusion Matrix"),
    ]

    available = [(file_name, caption) for file_name, caption in image_specs if os.path.exists(os.path.join(assets_dir, file_name))]

    if not available:
        st.info("No saved image assets were found. Add PNG files in an `assets` folder or use the interactive charts above.")
        return

    cols = st.columns(2)
    for idx, (file_name, caption) in enumerate(available):
        with cols[idx % 2]:
            st.image(os.path.join(assets_dir, file_name), caption=caption, use_container_width=True)


def show_dataset_overview(df):
    st.subheader("Dataset Overview")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Rows", f"{df.shape[0]:,}")
    metric_cols[1].metric("Columns", f"{df.shape[1]:,}")
    metric_cols[2].metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
    metric_cols[3].metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    with st.expander("Preview dataset"):
        st.dataframe(df.head(20), use_container_width=True)


def show_stroke_distribution(df):
    if "stroke" not in df.columns:
        st.warning("The dataset must contain a `stroke` column to show target visualizations.")
        return

    st.subheader("Stroke Class Distribution")
    counts = df["stroke"].value_counts().rename_axis("Stroke").reset_index(name="Count")
    counts["Stroke"] = counts["Stroke"].map({0: "No Stroke", 1: "Stroke"}).fillna(counts["Stroke"].astype(str))

    if PLOTLY_AVAILABLE:
        fig = px.bar(counts, x="Stroke", y="Count", text="Count", title="Target Class Count")
        fig.update_traces(textposition="outside")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(counts.set_index("Stroke"))


def show_categorical_stroke_rate(df):
    if "stroke" not in df.columns:
        return

    available_cats = [
        col for col in [
            "gender",
            "ever_married",
            "work_type",
            "Residence_type",
            "smoking_status",
            "hypertension",
            "heart_disease",
        ]
        if col in df.columns
    ]

    if not available_cats:
        return

    st.subheader("Stroke Rate by Category")
    selected_cat = st.selectbox("Choose a categorical feature", available_cats)

    rate_df = (
        df.groupby(selected_cat, dropna=False)["stroke"]
        .mean()
        .mul(100)
        .reset_index(name="Stroke Rate (%)")
        .sort_values("Stroke Rate (%)", ascending=False)
    )
    count_df = df[selected_cat].value_counts(dropna=False).rename_axis(selected_cat).reset_index(name="Patient Count")
    rate_df = rate_df.merge(count_df, on=selected_cat, how="left")
    rate_df[selected_cat] = rate_df[selected_cat].astype(str)

    if PLOTLY_AVAILABLE:
        fig = px.bar(
            rate_df,
            x=selected_cat,
            y="Stroke Rate (%)",
            text=rate_df["Stroke Rate (%)"].round(2),
            hover_data=["Patient Count"],
            title=f"Stroke Rate by {friendly_feature_name(selected_cat)}",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(height=420, xaxis_title=friendly_feature_name(selected_cat))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(rate_df.set_index(selected_cat)[["Stroke Rate (%)"]])

    st.caption("Check category sizes before trusting a high percentage; small groups can look misleading.")


def show_numeric_distribution(df):
    numeric_cols = [col for col in ["age", "avg_glucose_level", "bmi"] if col in df.columns]
    if not numeric_cols:
        return

    st.subheader("Numeric Feature Distribution")
    selected_num = st.selectbox("Choose a numeric feature", numeric_cols)

    plot_df = df[[selected_num] + (["stroke"] if "stroke" in df.columns else [])].dropna().copy()
    if "stroke" in plot_df.columns:
        plot_df["stroke_label"] = plot_df["stroke"].map({0: "No Stroke", 1: "Stroke"}).fillna(plot_df["stroke"].astype(str))

    if PLOTLY_AVAILABLE:
        if "stroke_label" in plot_df.columns:
            fig = px.histogram(
                plot_df,
                x=selected_num,
                color="stroke_label",
                nbins=35,
                marginal="box",
                title=f"Distribution of {friendly_feature_name(selected_num)} by Stroke Class",
            )
        else:
            fig = px.histogram(
                plot_df,
                x=selected_num,
                nbins=35,
                marginal="box",
                title=f"Distribution of {friendly_feature_name(selected_num)}",
            )
        fig.update_layout(height=450, xaxis_title=friendly_feature_name(selected_num))
        st.plotly_chart(fig, use_container_width=True)
    else:
        bins = pd.cut(plot_df[selected_num], bins=20)
        hist_df = bins.value_counts().sort_index().reset_index()
        hist_df.columns = [selected_num, "Count"]
        hist_df[selected_num] = hist_df[selected_num].astype(str)
        st.bar_chart(hist_df.set_index(selected_num))


def show_scatter_plot(df):
    required = {"age", "avg_glucose_level", "bmi"}
    if not required.issubset(set(df.columns)):
        return

    st.subheader("Relationship Between Numeric Features")

    x_axis = st.selectbox("X-axis", ["age", "avg_glucose_level", "bmi"], index=0)
    y_axis_options = [col for col in ["avg_glucose_level", "bmi", "age"] if col != x_axis]
    y_axis = st.selectbox("Y-axis", y_axis_options, index=0)

    plot_df = df[[x_axis, y_axis] + (["stroke"] if "stroke" in df.columns else [])].dropna().copy()
    if "stroke" in plot_df.columns:
        plot_df["stroke_label"] = plot_df["stroke"].map({0: "No Stroke", 1: "Stroke"}).fillna(plot_df["stroke"].astype(str))

    if PLOTLY_AVAILABLE:
        fig = px.scatter(
            plot_df,
            x=x_axis,
            y=y_axis,
            color="stroke_label" if "stroke_label" in plot_df.columns else None,
            opacity=0.7,
            title=f"{friendly_feature_name(y_axis)} vs {friendly_feature_name(x_axis)}",
        )
        fig.update_layout(height=450, xaxis_title=friendly_feature_name(x_axis), yaxis_title=friendly_feature_name(y_axis))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(plot_df.sample(min(100, len(plot_df))), use_container_width=True)
        st.caption("Install Plotly to view this as an interactive scatter plot.")


def show_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include="number").drop(columns=["id"], errors="ignore")

    if numeric_df.shape[1] < 2:
        return

    st.subheader("Numeric Correlation Heatmap")

    corr = numeric_df.corr(numeric_only=True).round(2)

    if PLOTLY_AVAILABLE:
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            title="Correlation Between Numeric Features",
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(corr, use_container_width=True)


# Load model artifacts.
try:
    model, model_columns = load_artifacts()
except FileNotFoundError as exc:
    st.error("Model files are missing. Make sure `stroke_random_forest_model.joblib` and `model_columns.joblib` are in the same folder as this app.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()


st.title("Stroke Prediction App")
st.write("This app predicts whether a patient is likely to have a stroke based on healthcare features.")
st.warning("This is a machine learning project demo, not a medical diagnosis tool.")

prediction_tab, data_tab, model_tab = st.tabs([
    "Prediction",
    "Dataset Visualizations",
    "Model Insights",
])


with prediction_tab:
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            age = st.slider("Age", 0.0, 100.0, 45.0, 1.0)
            hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            heart_disease = st.selectbox("Heart Disease", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        with col2:
            ever_married = st.selectbox("Ever Married", ["No", "Yes"])
            work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])

        with col3:
            avg_glucose_level = st.number_input("Average Glucose Level", min_value=40.0, max_value=300.0, value=100.0, step=1.0)
            bmi = st.number_input("BMI", min_value=10.0, max_value=100.0, value=28.0, step=0.1)
            smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

        submitted = st.form_submit_button("Predict Stroke Risk", use_container_width=True)

    input_data = make_input_dataframe(
        gender,
        age,
        hypertension,
        heart_disease,
        ever_married,
        work_type,
        residence_type,
        avg_glucose_level,
        bmi,
        smoking_status,
    )
    input_encoded = encode_input(input_data, model_columns)

    if submitted:
        prediction = model.predict(input_encoded)[0]
        probability = model.predict_proba(input_encoded)[0][1]

        result_col, chart_col = st.columns([1, 2])

        with result_col:
            st.subheader("Prediction Result")
            if prediction == 1:
                st.error("Predicted Class: Stroke Risk Detected")
            else:
                st.success("Predicted Class: No Stroke")
            show_probability_visual(probability)

        with chart_col:
            show_patient_profile(input_data)
    else:
        st.info("Fill in the patient details, then click the prediction button to view the result and charts.")


with data_tab:
    st.write("Use this tab to explore the dataset visually. Upload the CSV, or place it in the same folder as the app.")

    uploaded_csv = st.file_uploader("Upload stroke dataset CSV", type=["csv"])
    default_dataset = find_default_dataset()

    df = None
    if uploaded_csv is not None:
        df = load_csv(uploaded_csv)
        st.success("Using uploaded dataset.")
    elif default_dataset is not None:
        df = load_csv(default_dataset)
        st.success(f"Using dataset found in app folder: `{os.path.basename(default_dataset)}`")
    else:
        st.info("No dataset found. Upload a CSV above to enable dataset visualizations.")

    if df is not None:
        df = clean_dataset(df)

        show_dataset_overview(df)

        left_col, right_col = st.columns(2)
        with left_col:
            show_stroke_distribution(df)
        with right_col:
            show_categorical_stroke_rate(df)

        left_col, right_col = st.columns(2)
        with left_col:
            show_numeric_distribution(df)
        with right_col:
            show_scatter_plot(df)

        show_correlation_heatmap(df)


with model_tab:
    show_feature_importance(model, model_columns)
    st.divider()
    show_static_assets()
