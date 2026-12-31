# Image Processing and Recognition System

Linear Algebra Essentials (LAE) project 2. The application repairs a bad photo of a
handwritten numeric code (noise, lens distortion, camera tilt) and reads the digits.
All solvers are written from scratch on NumPy arrays; no OpenCV and no machine-learning library.

## Run

Windows: double-click `run_app.bat`. The first start creates `.venv` and installs the
packages, which needs the internet once. Any system, Python 3.10 or newer:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## Test and reproduce

    python -m pytest                  all tests
    python tools/experiments.py       every number and figure in results/

## Folders

| Path | Content |
|---|---|
| `app.py`, `views/` | Streamlit interface, one file per page |
| `lae/vectors.py` | dot product, norm, cosine similarity |
| `lae/systems.py` | LU, Gauss, Gauss-Jordan, determinant, Jacobi, Gauss-Seidel |
| `lae/spaces.py` | row reduction, rank, Gram-Schmidt, projection |
| `lae/polynomials.py` | Horner, Descartes, Vieta, Sturm, Cardano, Ferrari, Newton, bisection |
| `lae/eigen.py` | power iteration, Jacobi eigenvalues, one-sided Jacobi SVD |
| `lae/transforms.py` | rotation, scaling, shear, homography, lens model |
| `lae/imaging.py` | loading, greyscale, convolution, Otsu, corners, colour axes |
| `lae/recognition.py` | eigen-digits and SVD class subspaces |
| `lae/scanner.py` | the complete photo-to-code chain |
| `lae/verification.py` | independent checks (the only use of numpy.linalg in the package) |
| `lae/modules.py` | module titles: edit if your syllabus numbers them differently |
| `tests/`, `results/`, `docs/` | tests, measured results and figures, project documents |

Data and photo credits: `data/samples/CREDITS.txt`.
