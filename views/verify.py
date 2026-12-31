from views.common import *
from lae.verification import run

header("Verify the mathematics", "Each algorithm in this project was written from scratch. Here its result is compared with a second method, an identity or NumPy's own solver on fresh random data.")
seed = int(st.number_input("Random data set", 0, 9999, 0, help="Change the number to repeat every check on new data."))
rows = run(seed)
ok = [e <= t for *_, e, t in rows]
(st.success if all(ok) else st.error)(f"{sum(ok)} of {len(rows)} checks passed.")
st.dataframe({"Module": [r[0] for r in rows], "Result checked": [r[1] for r in rows], "Compared with": [r[2] for r in rows],
              "Largest error": [f"{r[3]:.1e}" for r in rows], "Allowed": [f"{r[4]:.0e}" if r[4] else "0" for r in rows],
              "Passed": ok}, hide_index=True, width="stretch", height=35 * len(rows) + 40)
