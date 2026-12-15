
import streamlit as st
from databricks.sdk import WorkspaceClient
from pathlib import Path

# Page setup

st.set_page_config(
    page_title="Iris Species Explorer",
    page_icon="🌸",
    layout="wide"
)

w = WorkspaceClient()

st.title("🌸 Welcome to Iris Species Explorer")
st.write(
    "Explore Iris flowers by changing their measurements "
    "and seeing what our machine learning model predicts."
)

# Configuration

FEATURES = ["sepal length (cm)","sepal width (cm)","petal length (cm)","petal width (cm)"]

SPECIES = { 0: "Setosa", 1: "Versicolor", 2: "Virginica"}

ENDPOINT_NAME = "iris-challenge"

IMAGE_FOLDER = Path(__file__).parent / "images"

SPECIES_IMAGES = {
    "Setosa": IMAGE_FOLDER / "setosa.jpg",
    "Versicolor": IMAGE_FOLDER / "versicolor.jpg",
    "Virginica": IMAGE_FOLDER / "virginica.jpg"
}

# Example flower measurements

EXAMPLES = {
    "Setosa": {
        "sepal length (cm)": 5.1,
        "sepal width (cm)": 3.5,
        "petal length (cm)": 1.4,
        "petal width (cm)": 0.2
    },
    "Versicolor": {
        "sepal length (cm)": 7.0,
        "sepal width (cm)": 3.2,
        "petal length (cm)": 4.7,
        "petal width (cm)": 1.4
    },
    "Virginica": {
        "sepal length (cm)": 6.3,
        "sepal width (cm)": 3.3,
        "petal length (cm)": 6.0,
        "petal width (cm)": 2.5
    }
}

# Enhancement 1: Example flower buttons

def load_example(species):
    for feature, value in EXAMPLES[species].items():
        st.session_state[feature] = value

# Set default slider values before creating the widgets
DEFAULTS = {
    "sepal length (cm)": 5.0,
    "sepal width (cm)": 5.0,
    "petal length (cm)": 5.0,
    "petal width (cm)": 5.0
}

for feature, value in DEFAULTS.items():
    if feature not in st.session_state:
        st.session_state[feature] = value


st.sidebar.header("🌼 Try an Example Flower")
st.sidebar.write("Choose a flower to load sample measurements.")

st.sidebar.button(
    "🌸 Setosa",
    on_click=load_example,
    args=("Setosa",)
)

st.sidebar.button(
    "🌼 Versicolor",
    on_click=load_example,
    args=("Versicolor",)
)

st.sidebar.button(
    "🌺 Virginica",
    on_click=load_example,
    args=("Virginica",)
)

# Flower measurement sliders

st.sidebar.header("Flower Measurements")

inputs = {}

for feature in FEATURES:
    inputs[feature] = st.sidebar.slider(
        feature,
        min_value=0.0,
        max_value=10.0,
        step=0.1,
        key=feature
    )

# Enhancement 2: Measurement dashboard

st.subheader("📏 Your Flower Measurements")

col1, col2, col3, col4 = st.columns(4)

columns = [col1, col2, col3, col4]

for col, feature in zip(columns, FEATURES):
    col.metric(
        label=feature,
        value=f"{inputs[feature]:.1f} cm"
    )

st.divider()

# Query the model serving endpoint

st.subheader("🔍 Model Prediction")

try:
    # Enhancement 3: Loading feedback
    with st.spinner("Analyzing your flower measurements..."):

        resp = w.serving_endpoints.query(
            name=ENDPOINT_NAME,
            dataframe_records=[inputs]
        )

    prediction = int(resp.predictions[0])
    predicted_species = SPECIES[prediction]

    # Enhancement 4: Prediction feedback
    st.success(f"Our model predicts: {predicted_species}!")

    # Display a picture of the predicted species
    image_path = SPECIES_IMAGES[predicted_species]

    if image_path.exists():
        st.image(
            str(image_path),
            caption=f"Predicted species: {predicted_species}",
            width=400
        )
    else:
        st.info(
            f"Add a picture for {predicted_species} "
            f"at {image_path} to display it here."
        )

except Exception as e:
    st.error(
        "We couldn't get a prediction. "
        "Please check the endpoint and try again."
    )

    st.caption(f"Technical details: {e}")
