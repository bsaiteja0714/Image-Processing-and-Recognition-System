from views.common import *
from lae.modules import MODULES

header("Module map", "Where each of the ten modules does real work in reading a handwritten code.")
st.dataframe({"Module": list(MODULES), "Topic": [t for t, _ in MODULES.values()], "Use in this system": [u for _, u in MODULES.values()]},
             hide_index=True, width="stretch", height=35 * 10 + 40)
st.write("The titles are kept in `lae/modules.py`. Edit them there if your syllabus words them differently.")
st.caption("Digit data: E. Alpaydin and C. Kaynak, Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, CC BY 4.0. "
           "Sample photos: see data/samples/CREDITS.txt.")
