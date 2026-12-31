"""Image Processing and Recognition System - start with:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Image Processing and Recognition System", page_icon="🔎", layout="wide")
P = lambda f, t, i, **k: st.Page(f"views/{f}.py", title=t, icon=f":material/{i}:", **k)
st.navigation({
    "Application": [P("read_code", "Read a handwritten code", "document_scanner", default=True)],
    "Correct an image": [
        P("matrix", "Image as a matrix", "grid_on"),
        P("transform", "Rotate, scale, transform", "transform"),
        P("denoise", "Remove noise", "blur_on"),
        P("lens", "Correct the lens", "camera"),
        P("straighten", "Straighten a page", "crop_rotate"),
    ],
    "Analyse and recognise": [
        P("features", "Features and colours", "scatter_plot"),
        P("compress", "Compress with SVD", "compress"),
        P("recognise", "Recognise a digit", "pin"),
    ],
    "Check": [P("verify", "Verify the mathematics", "fact_check"), P("modules", "Module map", "account_tree")],
}).run()
