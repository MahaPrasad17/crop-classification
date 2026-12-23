"""Demo app: streamlit run app.py"""
import streamlit as st
from PIL import Image

from predict import load, predict

st.set_page_config(page_title="Crop classification")
st.title("Crop classification")

VIEWS = {"Ground photo (30 crops)": "ground", "Satellite tile (10 land-use classes)": "satellite"}
task = VIEWS[st.radio("Image type", list(VIEWS), horizontal=True)]


@st.cache_resource
def cached(task):
    return load(task)


files = st.file_uploader("Images", type=["jpg", "jpeg", "png", "tif", "tiff", "webp"],
                         accept_multiple_files=True)
for file in files or []:
    image = Image.open(file)
    result = predict(task, [image], cached(task))[0]
    left, right = st.columns(2)
    left.image(image, caption=file.name, use_container_width=True)
    with right:
        st.subheader(result["label"])
        if task == "satellite":
            st.write("Cultivated" if result["cultivated"] else "Uncultivated / not cropland")
        for name, p in result["top3"]:
            st.progress(p, text=f"{name}: {p:.0%}")
        if result["needs_review"]:
            st.warning("Low confidence: check this one by eye.")
