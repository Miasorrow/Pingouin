import streamlit as st
import requests
from PIL import Image

st.title("🐧 Penguin Classifier")
st.write("Upload an image of a penguin and get the predicted species!")

# Upload d'image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Afficher l'image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)
    st.write("Classifying...")

    # Préparer le fichier correctement pour requests
    # ⚡ important : utiliser getvalue() pour avoir les bytes
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

    try:
        # Appel à l'API FastAPI
        response = requests.post("http://127.0.0.1:8000/predict", files=files)
        response.raise_for_status()
        result = response.json()

        if "error" in result:
            st.error(result["error"])
        else:
            st.subheader("✅ Prediction Result")
            st.write(f"**Predicted class:** {result['prediction']}")
            st.write(f"**Confidence:** {result['confidence']*100:.2f}%")

            st.subheader("Top 3 predictions")
            for item in result["top_3"]:
                st.write(f"- {item['class']} : {item['confidence']*100:.2f}%")
            

    except requests.exceptions.RequestException as e:
        st.error(f"Error calling API: {e}")
