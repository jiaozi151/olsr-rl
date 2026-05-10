import numpy as np


class WirelessChannel:
    """Air-to-ground wireless channel model."""

    def __init__(self, freq_ghz: float = 2.4, noise_figure: float = 5.0):
        self.freq_ghz = freq_ghz
        self.noise_figure = noise_figure
        self._rng = np.random.default_rng()

    def path_loss(self, distance: float, los: bool = True) -> float:
        """Free-space or two-ray path loss (dB)."""
        if distance < 1e-3:
            return 0.0
        if los:
            return 20 * np.log10(distance) + 20 * np.log10(self.freq_ghz) + 32.45
        else:
            ht, hr = 50.0, 2.0
            return 40 * np.log10(distance) - 20 * np.log10(ht) - 20 * np.log10(hr)

    def snr(self, tx_power_dbm: float, distance: float, los: bool = True) -> float:
        """Compute SNR in dB."""
        pl = self.path_loss(distance, los)
        noise = -174 + 10 * np.log10(10e6) + self.noise_figure  # 10 MHz bandwidth
        return tx_power_dbm - pl - noise

    def packet_delivery_ratio(self, tx_power_dbm: float, distance: float, los: bool = True) -> float:
        """Simplified PDR based on SNR threshold."""
        snr_val = self.snr(tx_power_dbm, distance, los)
        if snr_val < -5:
            return 0.0
        elif snr_val > 10:
            return 1.0
        else:
            return (snr_val + 5) / 15.0
