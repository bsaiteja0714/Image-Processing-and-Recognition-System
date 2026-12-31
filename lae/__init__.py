"""Linear-algebra engine written from first principles on top of NumPy arrays.

NumPy is used only for storage and elementary arithmetic.  No file in this
package calls numpy.linalg, numpy.roots or any other ready-made solver; those
appear only in tests/ and verification.py, as an independent check.
"""
