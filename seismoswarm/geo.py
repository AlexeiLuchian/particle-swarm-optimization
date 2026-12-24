import numpy as np

KM_PE_GRAD = 111.195  # lungimea unui grad de meridian (km)


class ProiectieLocala:
    """Transforma (lat, lon) in (E, N) – km spre est si spre nord fata de (lat0, lon0)."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self._kx = KM_PE_GRAD * np.cos(np.radians(self.lat0))  # km pe grad de longitudine
        self._ky = KM_PE_GRAD  # km pe grad de latitudine

    def in_km(self, lat, lon):
        """(lat, lon) in grade -> (E, N) in km."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        return (lon - self.lon0) * self._kx, (lat - self.lat0) * self._ky

    def in_grade(self, E, N):
        """(E, N) in km -> (lat, lon) in grade."""
        E = np.asarray(E, dtype=float)
        N = np.asarray(N, dtype=float)
        return self.lat0 + N / self._ky, self.lon0 + E / self._kx
