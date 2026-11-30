# backend.py
import numpy as np
import mpmath as mp

class NumpyBackend:
    """Backend for numpy matrix"""
    def asarray(self, a): return np.asarray(a, dtype=float)
    def solve(self, A, b): return np.linalg.solve(A, b)
    def inv(self, A): return np.linalg.inv(A)
    def eig(self, A): return np.linalg.eig(A)
    def transpose(self, A): return A.T

class MpmathBackend:
    """Backend for mpmath matrix"""
    def __init__(self, dps=50): self.dps = dps
    def asarray(self, a): return mp.matrix(a)
    def solve(self, A, b):
        with mp.workdps(self.dps):
            return mp.lu_solve(A, b)
    def inv(self, A):
        with mp.workdps(self.dps):
            return A**-1
    def eig(self, A):
        with mp.workdps(self.dps):
            return mp.eig(A)
    def transpose(self, A):
        with mp.workdps(self.dps):
            return A.T


class Matrix:
    def __init__(self, data, dtype=None, dps=None):
        self._be = select_backend(data, dtype, dps)   # decided once
        self._data = self._be.asarray(data)

    def solve(self, b):
        b = self._be.asarray(b)
        return Matrix._wrap(self._be, self._be.solve(self._data, b))

    def __matmul__(self, other):
        be = promote(self._be, other)                 # mixed-type rule
        return Matrix._wrap(be, be.matmul(be.convert(self._data), be.convert(other._data)))

    @property
    def T(self):
        return self._be.transpose(self._data)


    @property
    def I(self):
        return self._be.inv(self._data)

