"""Module numbering. The guidelines fix Modules 7-9 as Theory of Equations but
do not list the other titles.  If your syllabus differs, edit the titles here:
the application reads this table everywhere."""

MODULES = {
    1: ("Vectors", "Digits as vectors; norms, dot product, cosine similarity"),
    2: ("Matrices and matrix operations", "Image = matrix; greyscale, contrast, convolution"),
    3: ("Determinants and inverse", "Invertibility test and inverse mapping of every warp"),
    4: ("Systems of linear equations", "Page corners give an 8x8 system; noise removal by Jacobi / Gauss-Seidel"),
    5: ("Vector spaces, basis and rank", "Orthonormal eigen-digit basis, projection, rank of an image"),
    6: ("Linear transformations", "Rotation, scaling, shear, reflection, homography"),
    7: ("Theory of Equations I: roots and coefficients", "Descartes, Vieta and Sturm checks on the lens polynomial"),
    8: ("Theory of Equations II: cubic and quartic", "Cardano / Ferrari invert the lens polynomial"),
    9: ("Theory of Equations III: numerical roots", "Horner, bisection and Newton-Raphson for every pixel radius"),
    10: ("Eigenvalues, eigenvectors and SVD", "Feature analysis, compression, recognition"),
}


def tag(*numbers):
    return "  ·  ".join(f"Module {n}: {MODULES[n][0]}" for n in numbers)
