import copy
import os

import h5py
import numpy as np
import yaml
from tqdm import tqdm

from bbhx.waveformbuild import BBHWaveformFD
from bbhx.utils.constants import MTSUN_SI, YRSID_SI
import lisatools.sensitivity as lisasens
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity

from pembhb import ROOT_DIR, FMIN_FLOOR
from pembhb import get_numpy_dtype, get_numpy_complex_dtype
from pembhb.sampler import UniformSampler
from pembhb.psd_veto import bin_widths, bands_to_mask, reference_veto_bands, REF_FMAX
from pembhb.heterodyne import Heterodyne, HeterodynedNoise
from pembhb.tapered_noise import TaperedNoise, tukey


WEEK_SI = 7 * 24 * 3600
DAY_SI = 24 * 3600
# lowest bbhx frequency on the round-trip generation grid (below every mode's switch-on)
F_GEN_MIN = 3e-5


# Ajith+ 2008 (arXiv:0710.2335) phenomenological IMR coefficients for the
# non-spinning amplitude transition frequencies (Eqs. 4.18--4.19).
# Each frequency is f = (a*eta^2 + b*eta + c) / (pi * G M / c^3).
_AJITH_COEFFS = {
    "f_merger": (2.9740e-1, 4.4810e-2, 9.5560e-2),
    "f_ring":   (5.9411e-1, 8.9794e-2, 1.9111e-1),
    "sigma":    (5.0801e-1, 7.7515e-2, 2.2369e-2),
    "f_cut":    (8.4845e-1, 1.2848e-1, 2.7299e-1),
}


def ajith_transition_frequencies(m1_msun, m2_msun):
    """Return f_merger, f_ring, sigma, f_cut [Hz] for total mass M = m1+m2 [Msun]
    and symmetric mass ratio eta = m1*m2 / M^2. Vectorised over the inputs."""
    m1 = np.asarray(m1_msun)
    m2 = np.asarray(m2_msun)
    M = m1 + m2
    eta = (m1 * m2) / (M * M)
    denom = np.pi * MTSUN_SI * M  # = pi * G * M / c^3, in seconds
    out = {}
    for name, (a, b, c) in _AJITH_COEFFS.items():
        out[name] = (a * eta**2 + b * eta + c) / denom
    return out

# =========================================================================
# Shared helper functions
# =========================================================================

_SENS_MAP = {
    "A": lisasens.A2TDISens,
    "E": lisasens.E2TDISens,
    "T": lisasens.T2TDISens,
}


def build_asd(freqs, channels, noise_model):
    """Build ASD array for given frequency grid and TDI channels."""
    asd = np.zeros((len(channels), len(freqs)))
    psd_kwargs = {"model": noise_model, "return_type": "ASD"}
    for i, ch in enumerate(channels):
        asd[i] = get_sensitivity(freqs, sens_fn=_SENS_MAP[ch], **psd_kwargs)
    return asd


def generate_noise_fd(rng, asd, df, n_obs):
    """Generate coloured Gaussian noise in FD with per-bin df.

    :param rng: NumPy random generator
    :param asd: ASD array, shape (n_channels, n_freqs)
    :param df: frequency bin widths — scalar or array of shape (n_freqs,)
    :param n_obs: number of observations (batch size)
    :return: complex noise array, shape (n_obs, n_channels, n_freqs)
    """
    n_channels, n_freqs = asd.shape
    z = (rng.normal(size=(n_obs, n_channels, n_freqs))
         + 1j * rng.normal(size=(n_obs, n_channels, n_freqs)))
    # df can be scalar (uniform grid) or 1-D array (non-uniform grid)
    return z * (asd / np.sqrt(4 * df))[None, :, :]


def compute_snr_fd(signal, freqs, asd, df, fmin_highpass=FMIN_FLOOR):
    """Compute FD SNR with per-bin df.

    :param signal: complex FD data, shape (n_obs, n_channels, n_freqs)
    :param freqs: frequency grid, shape (n_freqs,)
    :param asd: ASD array, shape (n_channels, n_freqs)
    :param df: bin widths — scalar or array of shape (n_freqs,)
    :param fmin_highpass: high-pass cutoff frequency
    :return: SNR values, shape (n_obs,)
    """
    mask = freqs >= fmin_highpass
    data_over_asd = signal[..., mask] / asd[..., mask]
    prod = data_over_asd * data_over_asd.conj()
    # df may be scalar or 1-D; broadcast over (n_obs, n_channels)
    df_masked = df[mask] if np.ndim(df) > 0 else df
    weighted = prod * df_masked
    SNR2 = 4.0 * np.sum(weighted, axis=(1, 2)).real
    return np.sqrt(SNR2)


def setup_bbhx(backend):
    """Initialise BBHWaveformFD and orbits for a given backend."""
    orbits = EqualArmlengthOrbits(force_backend=backend)
    orbits.configure(linear_interp_setup=True)
    resp_kwargs = {
        "TDItag": "AET",
        "rescaled": False,
        "orbits": orbits,
        "tdi2": True
    }
    wfd = BBHWaveformFD(
        amp_phase_kwargs=dict(run_phenomd=False),
        response_kwargs=resp_kwargs,
        force_backend=backend,
    )
    return wfd


# =========================================================================
# FD-only simulator with custom frequency grids
# =========================================================================

class MBHBSimulatorFD:
    """MBHB simulator returning FD data on linear or log frequency grids.

    Without ``waveform_params.td`` no FFT is computed: bbhx is evaluated on
    fmin + j/T (linear) or a log grid. With ``td`` the grid is the DFT grid
    k/T of the cut [t_obs_start, t_obs_end], up to 1/(2 dt), and with
    ``td.round_trip`` bbhx runs on [t_obs_start - lookback, t_obs_end], then
    irfft -> cut -> optional Tukey -> rfft (``td_signal`` + ``cut_to_fd``).
    The MCMC / likelihood scripts call bbhx with ``waveform_kwargs`` directly
    and do not see the round trip.
    """

    def __init__(self, conf, sampler_init_kwargs, seed=0,
                 n_freq_bins=4096, freq_spacing="linear", sampler=None):
        """
        :param conf: datagen config dict (see configs/datagen_config.yaml)
        :param sampler_init_kwargs: dict with 'prior_bounds' key
        :param seed: RNG seed
        :param n_freq_bins: number of frequency bins (default 4096)
        :param freq_spacing: 'linear' or 'log'
        :param sampler: optional pre-built sampler (overrides sampler_init_kwargs)
        """
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler if sampler is not None else UniformSampler(**sampler_init_kwargs, rng=self.rng)
        self.backend_name = conf.get("backend", "cpu")

        self.channels = conf["waveform_params"]["channels"]
        self.channel_map = {ch: i for i, ch in enumerate(self.channels)}
        self.channels_idx = [self.channel_map[ch] for ch in self.channels]
        self.n_channels = len(self.channels)
        self.modes = conf["waveform_params"]["modes"]

        self.t_obs_start_SI = conf["waveform_params"].get("t_obs_start", 0.0) * DAY_SI
        self.t_obs_end_SI = self.t_obs_start_SI + conf["waveform_params"]["duration"] * WEEK_SI
        self.obs_length = self.t_obs_end_SI - self.t_obs_start_SI

        # Frequency grid — free from FFT constraints. The requested fmin
        # (from waveform_params.fmin, defaulting to FMIN_FLOOR) competes with
        # 1/T_obs; whichever is *larger* wins, so the grid never extends below
        # max(requested_fmin, 1/T_obs) and there are no PSD-masked dead bins
        # to worry about downstream.
        td = conf["waveform_params"].get("td")
        if td is not None:
            if "fmax" in conf["waveform_params"]:
                raise ValueError("waveform_params.fmax is set by td.dt (fmax = 1/(2 dt)); remove it.")
            if freq_spacing != "linear":
                raise ValueError("td requires freq_spacing: linear (the DFT grid k/T)")
            nyquist = 0.5 / td["dt"]
            self.fmax = float(td.get("fmax", nyquist))   # top of the kept band; the grid still goes to Nyquist
            if self.fmax > nyquist:
                raise ValueError(f"td.fmax = {self.fmax:g} Hz is above Nyquist 1/(2 dt) = {nyquist:g} Hz")
        else:
            self.fmax = conf["waveform_params"]["fmax"]
        if self.fmax > REF_FMAX:
            raise ValueError(
                f"fmax={self.fmax:g} exceeds the PSD-veto reference grid "
                f"({REF_FMAX:g} Hz); TDI nulls above it would go undetected."
            )
        fmin_request = conf["waveform_params"].get("fmin", FMIN_FLOOR)
        self.fmin = max(fmin_request, 1.0 / self.obs_length)
        self.freq_spacing = freq_spacing
        self.td = td
        self.round_trip = bool(td and td["round_trip"])
        self.noise_model = None
        self.het = None
        self.taper_w2 = 1.0

        if td is not None:
            # DFT grid of the cut window: f_k = k / T_obs, k/T < 1/(2 dt) (Nyquist bin is real-only)
            self.dt = float(td["dt"])
            self.n_time = int(round(self.obs_length / self.dt))
            f_dft = np.fft.rfftfreq(self.n_time, self.dt)
            self.keep_idx = np.flatnonzero((f_dft >= self.fmin) & (f_dft < self.fmax))
            self.freqs = f_dft[self.keep_idx]
            self.n_freq_bins = len(self.freqs)
            step = 1.0 / self.obs_length
        elif freq_spacing == "linear":
            # df = 1/T_obs is the natural FFT spacing; downsamplefactor lets
            # the user thin the grid when df would otherwise produce too many
            # bins. n_freq_bins becomes a consequence of the grid, not an input.
            downsamplefactor = conf["waveform_params"].get("downsamplefactor", 1)
            if downsamplefactor != 1:
                raise NotImplementedError(
                    f"downsamplefactor={downsamplefactor}: only 1 is supported "
                    "(coarser grids mis-scale the noise by sqrt(downsamplefactor))."
                )
            df = 1.0 / self.obs_length
            step = downsamplefactor * df
            self.freqs = np.arange(self.fmin, self.fmax, step)
            self.n_freq_bins = len(self.freqs)
        elif freq_spacing == "log":
            self.n_freq_bins = n_freq_bins
            self.freqs = np.logspace(
                np.log10(self.fmin), np.log10(self.fmax), n_freq_bins
            )
        else:
            raise ValueError(f"freq_spacing must be 'linear' or 'log', got '{freq_spacing}'")

        # Drop bins inside the TDI nulls: the PSD collapses there but the
        # splined response does not, so 1/S diverges. On a linear grid the
        # deleted bins are just missing data: no interpolation is needed.
        self.psd_veto_bands = reference_veto_bands(
            self.channels, conf["waveform_params"]["noise"]
        )
        vetoed = bands_to_mask(self.freqs, self.psd_veto_bands)
        if vetoed.any():
            self.freqs = self.freqs[~vetoed]
            if td is not None:
                self.keep_idx = self.keep_idx[~vetoed]
            self.n_freq_bins = len(self.freqs)
            print(f"[MBHBSimulatorFD] PSD veto: dropped {vetoed.sum()} bins "
                  f"across {len(self.psd_veto_bands)} TDI-null bands.")

        # Per-bin frequency widths for inner products and noise colouring.
        # Linear grid: each kept bin is one DFT coefficient of width 1/T, also
        # next to a veto gap (widening it would count one noise draw many times).
        if freq_spacing == "linear":
            self.df = np.full(self.freqs.size, step)
        else:
            self.df = bin_widths(self.freqs)

        noise_model = conf["waveform_params"]["noise"]
        if td is not None and (self.round_trip or td.get("taper_days", 0)):
            self._setup_window(td, noise_model)
        if self.round_trip:
            self._setup_round_trip(td)
        elif self.noise_model is not None:
            print("[MBHBSimulatorFD] native signal with tapered noise: valid only above the switch-on band.")

        # ASD. The grid starts at fmin >= FMIN_FLOOR by construction, so no
        # masking is needed; ``filtered_asd`` is kept as an alias for the
        # raw ``asd`` for backward compatibility with downstream consumers.
        # With a taper, the ASD is the effective one of the tapered noise,
        # sqrt(<w^2>) * ASD, so noise_scale / whitening / SNR keep unit variance.
        self.asd = build_asd(self.freqs, self.channels, noise_model) * np.sqrt(self.taper_w2)
        self.filtered_asd = self.asd.copy()
        self.psd_fmin_mask = conf["waveform_params"].get("psd_fmin_mask", None)
        if self.psd_fmin_mask is not None:
            n_masked = int((self.freqs < self.psd_fmin_mask).sum())
            self.filtered_asd[:, self.freqs < self.psd_fmin_mask] = 0
            print(
                f"[MBHBSimulatorFD] PSD mask active: zeroed ASD in "
                f"{n_masked} bins below {self.psd_fmin_mask:.3e} Hz "
                f"(out of {len(self.freqs)} total)."
            )
        # the round trip cuts on this grid; with td.heterodyne, freqs / df / asd become the binned grid
        self.fine_freqs, self.fine_df, self.fine_asd = self.freqs, self.df, self.asd
        if td is not None and td.get("heterodyne") is not None:
            self._setup_heterodyne(td["heterodyne"])

        # BBHx waveform generator
        self.wfd = setup_bbhx(self.backend_name)
        self.xp = self.wfd.xp

        # bbhx window: the cut itself, or [t_obs_start - lookback, t_obs_end] for the round trip
        t_bbhx_start = self.t_gen_start_SI if self.round_trip else self.t_obs_start_SI
        freqs_bbhx = self.f_gen[self.gen_band] if self.round_trip else self.freqs
        self.waveform_kwargs = {
            "t_obs_start": t_bbhx_start / YRSID_SI,
            "t_obs_end": self.t_obs_end_SI / YRSID_SI,
            "freqs": self.xp.asarray(freqs_bbhx),
            "modes": self.modes,
            "direct": False,
            "fill": True,
            "compress": True,
            "squeeze": False,
            "length": td.get("bbhx_length", 4096) if td is not None else 1024,
        }

        self.info = {
            "backend": self.backend_name,
            "seed": seed,
            "conf": conf,
            "sampler_init_kwargs": sampler_init_kwargs,
            "channels": list(self.channels),
            "n_channels": self.n_channels,
            "freq_spacing": freq_spacing,
            "n_freq_bins": self.n_freq_bins,
            "fmin": float(self.fmin),
            "fmax": float(self.fmax),
            "taper_w2": self.taper_w2,
        }
        if self.het is not None:
            self.info["heterodyne"] = {"file": self.td["heterodyne"]["file"], "n_bins": self.n_freq_bins,
                                       "eps": self.het.eps, "n_fine_bins": int(self.fine_freqs.size)}

    # -----------------------------------------
    def _setup_round_trip(self, td):
        """Generation grid [t_obs_start - lookback, t_obs_end]."""
        self.t_gen_start_SI = self.t_obs_start_SI - td["lookback_days"] * DAY_SI
        if self.t_gen_start_SI < 0:
            raise ValueError(
                f"t_obs_start - lookback = {self.t_gen_start_SI / DAY_SI:.2f} d < 0: the orbit table "
                "starts at t = 0. Shift the timeline by one year (t_obs_start += 365.2422 d; the "
                "orbits are periodic in YRSID_SI)."
            )
        self.n_gen = int(round((self.t_obs_end_SI - self.t_gen_start_SI) / self.dt))
        self.t_gen_start_SI = self.t_obs_end_SI - self.n_gen * self.dt
        self.f_gen = np.fft.rfftfreq(self.n_gen, self.dt)
        # full band before the cut: zeroing vetoed / sub-fmin bins here would ring into the kept ones
        self.gen_band = np.flatnonzero(self.f_gen >= F_GEN_MIN)
        self.chunk = int(td.get("chunk", 8))

    def _setup_window(self, td, noise_model):
        """Taper of the cut window and the noise model of the tapered data."""
        self.window = tukey(self.n_time, int(round(td["taper_days"] * DAY_SI / self.dt)),
                            td.get("taper_sides", "both"),
                            int(round(td.get("taper_days_end", td["taper_days"]) * DAY_SI / self.dt)))
        self.taper_w2 = float(np.mean(self.window ** 2))
        if td["taper_days"] > 0:
            f_dft = np.fft.rfftfreq(self.n_time, self.dt)
            sigma = np.zeros((self.n_channels, f_dft.size))
            sigma[:, 1:] = build_asd(f_dft[1:], self.channels, noise_model) * np.sqrt(self.obs_length / 4)
            self.noise_model = TaperedNoise(sigma, self.window, self.keep_idx, self.dt, self.t_obs_start_SI)
        self._dev_cache = None

    def _setup_heterodyne(self, het_conf):
        """Publish the relative-binned grid of ``het_conf['file']`` (heterodyne.py) as freqs / df / asd."""
        if not (self.round_trip and self.noise_model is not None):
            raise ValueError("td.heterodyne needs td.round_trip: true and td.taper_days > 0")
        if self.psd_fmin_mask is not None:
            raise ValueError("td.heterodyne does not support psd_fmin_mask")
        self.het = Heterodyne.load(os.path.expandvars(het_conf["file"]))
        if not np.array_equal(self.het.fine_freqs, self.freqs):
            raise ValueError(f"{het_conf['file']} was built on a different fine grid")
        self.freqs, self.df, self.asd = self.het.freqs, self.het.df, self.het.asd
        self.filtered_asd = self.asd.copy()
        self.n_freq_bins = self.het.n_bins
        self.noise_model = HeterodynedNoise(self.noise_model, self.het, het_conf.get("noise_chunk", 16))
        if self.backend_name.startswith("cuda"):
            self.noise_model._factor("cuda")   # build or load L before the ring and the model take the GPU
        print(f"[MBHBSimulatorFD] heterodyne: {self.fine_freqs.size} fine bins -> {self.n_freq_bins} "
              f"(eps {self.het.eps:.3f}, {het_conf['file']})")

    def td_signal(self, inj, t_start):
        """bbhx on the full band of the DFT grid of [t_start, t_obs_end] -> irfft.

        :param inj: bbhx parameters, shape (12, B)
        :return: (B, n_channels, n) time series at dt on the backend; sample j is at
            t_obs_end - (n - j) dt. ``t_start`` is rounded to a whole number of samples.
        """
        xp = self.xp
        n = int(round((self.t_obs_end_SI - t_start) / self.dt))
        t_start = self.t_obs_end_SI - n * self.dt
        f = np.fft.rfftfreq(n, self.dt)
        band = np.flatnonzero(f >= F_GEN_MIN)
        kw = dict(self.waveform_kwargs, freqs=xp.asarray(f[band]), t_obs_start=t_start / YRSID_SI)
        h = self.wfd(*inj.copy(), **kw)[:, self.channels_idx]
        H = xp.zeros(h.shape[:2] + (f.size,), dtype=complex)
        H[..., xp.asarray(band)] = h * xp.exp(2j * np.pi * xp.asarray(f[band]) * t_start)
        return xp.fft.irfft(H, n=n, axis=-1) / self.dt

    def cut_to_fd(self, x):
        """Last T_obs of x (ending at t_obs_end) -> taper -> dt * rfft -> kept bins, absolute-time phase."""
        xp = np if isinstance(x, np.ndarray) else self.xp
        if xp is np:
            win, keep, phase = self.window, self.keep_idx, np.exp(-2j * np.pi * self.fine_freqs * self.t_obs_start_SI)
        else:
            if self._dev_cache is None:
                self._dev_cache = (xp.asarray(self.window), xp.asarray(self.keep_idx),
                                   xp.exp(-2j * np.pi * xp.asarray(self.fine_freqs) * self.t_obs_start_SI))
            win, keep, phase = self._dev_cache
        X = self.dt * xp.fft.rfft(x[..., -self.n_time:] * win, axis=-1)
        return X[..., keep] * phase

    def _device_waveform(self, inj):
        """(n_obs, n_channels, n_freq_bins) on the backend, before any host copy.

        With td.heterodyne each chunk is binned right after the cut, so the fine grid never piles up.
        """
        if not self.round_trip:
            return self.wfd(*inj.copy(), **self.waveform_kwargs)[:, self.channels_idx]
        binned = (lambda x: x) if self.het is None else self.het.bin
        parts = [binned(self.cut_to_fd(self.td_signal(inj[:, i:i + self.chunk], self.t_gen_start_SI)))
                 for i in range(0, inj.shape[1], self.chunk)]
        return parts[0] if len(parts) == 1 else self.xp.concatenate(parts, axis=0)

    def waveform(self, bbhx_params):
        """Noise-free FD waveforms for bbhx parameters (12, B), as a numpy array (B, C, F)."""
        wave = self._device_waveform(bbhx_params)
        return np.asarray(wave.get() if hasattr(wave, "get") else wave)


    # -----------------------------------------
    def generate(self, inj, keep_on_gpu=False, host_out=None):
        """Generate FD waveform for a batch of injections.

        :param inj: injection parameters, shape (n_params, n_obs)
        :param keep_on_gpu: if True, skip the device->host copy and return a
            torch CUDA tensor (zero-copy from the cupy result via dlpack).
            Requires a CUDA backend. Used by the streaming producer.
        :param host_out: optional pinned host array of shape
            ``(>= n_obs, n_channels, n_freq_bins)`` in the complex dtype. On a CUDA
            backend the cast and channel slice run on the GPU and the result is
            copied straight into ``host_out[:n_obs]``, which is returned (a view,
            overwritten by the next call). Avoids pageable host allocations,
            which dominate generation time when host memory is under pressure.
        :return: wave_fd — shape (n_obs, n_channels, n_freq_bins); numpy array
            (``keep_on_gpu=False``) or torch CUDA tensor (``keep_on_gpu=True``).
        """
        n_obs = inj.shape[1]

        wave = self._device_waveform(inj)

        if host_out is not None and hasattr(wave, "get"):
            dev = wave.astype(get_numpy_complex_dtype())
            out = host_out[:n_obs]
            dev.get(out=out)
            return out

        if keep_on_gpu:
            if not hasattr(wave, "get"):
                raise RuntimeError(
                    "keep_on_gpu=True requires a CUDA backend, but waveform "
                    f"generator on backend '{self.backend_name}' returned a host array."
                )
            import torch
            from pembhb import get_torch_complex_dtype
            wave = torch.from_dlpack(wave)  # zero-copy cupy -> torch (stays on GPU)
            return wave.to(get_torch_complex_dtype())

        if hasattr(wave, "get"):
            wave = wave.get()
        return wave.astype(get_numpy_complex_dtype())

    # -----------------------------------------
    def sample(self, N, keep_on_gpu=False, host_out=None):
        """Draw N samples from the prior and simulate FD data.

        :param N: number of samples
        :param keep_on_gpu: forwarded to :meth:`generate`; when True the
            returned ``wave_fd`` is a torch CUDA tensor.
        :param host_out: forwarded to :meth:`generate` (pinned output buffer).
        :return: dict with keys 'parameters', 'bbhx_parameters', 'wave_fd'
        """
        z, inj = self.sampler.sample(N, self.t_obs_end_SI)
        wave_fd = self.generate(z, keep_on_gpu=keep_on_gpu, host_out=host_out)
        return {
            "parameters": inj,
            "bbhx_parameters": z,
            "wave_fd": wave_fd,
        }

    # -----------------------------------------
    def get_SNR_FD(self, signal):
        return compute_snr_fd(signal, self.freqs, self.asd, self.df)

    # -----------------------------------------
    def sample_and_store(self, filename: str, N: int, batch_size=None,
                         store_noise: bool = False, noise_seed: int = 0):
        """Sample N waveforms and store FD-only data to HDF5.

        :param filename: output HDF5 path
        :param N: total number of samples
        :param batch_size: samples per batch (default N/10)
        :param store_noise: if True, also draw and persist a fixed noise
            realisation per sample under the ``noise_fd`` HDF5 dataset.  The
            draw uses an independent RNG seeded by ``noise_seed`` so signal
            and noise sampling are decoupled. With a taper, the noise goes
            through ``noise_model`` (tapered circle noise).
        :param noise_seed: seed for the noise RNG when ``store_noise=True``.
        """
        if batch_size is None:
            batch_size = max(1, int(N / 10.0))

        noise_rng = np.random.default_rng(noise_seed) if store_noise else None
        noise_gen = None
        if store_noise and self.noise_model is not None:
            import torch
            noise_gen = torch.Generator().manual_seed(int(noise_seed))

        with h5py.File(filename, "a") as f:
            ds = self._create_datasets(f, N, store_noise)
            if store_noise:
                f.attrs["noise_seed"] = int(noise_seed)
            print("Sampling and storing FD-only simulations to", filename)
            for i in tqdm(range(0, N, batch_size)):
                batch_end = min(i + batch_size, N)
                out = self.sample(batch_end - i)
                noise = self.draw_noise(batch_end - i, noise_rng, noise_gen) if store_noise else None
                self._write_batch(ds, i, out["parameters"], out["bbhx_parameters"], out["wave_fd"], noise)

            print("HDF5 dataset shapes (current state):")
            for dname in ["source_parameters", "frequencies", "df",
                          "wave_fd", "noise_fd", "snr", "f_ISCO",
                          "f_merger", "f_ring", "sigma", "f_cut", "asd"]:
                if dname in f:
                    print(f"  {dname}: shape={tuple(f[dname].shape)}, dtype={f[dname].dtype}")

        self.save_info_yaml(filename=filename, overwrite=True)

    def draw_noise(self, n, rng=None, generator=None):
        """(n, C, F) noise as numpy: tapered circle noise with a taper, else the diagonal draw
        ``(re + j im) * filtered_asd / sqrt(4 df)`` used by mbhb_collate_fn."""
        if self.noise_model is not None:
            import torch
            z = self.noise_model.draw(n, dtype=torch.float64, generator=generator)
            return z.numpy().astype(get_numpy_complex_dtype())
        rng = rng if rng is not None else self.rng
        shape = (n, self.n_channels, self.n_freq_bins)
        z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return (z * (self.filtered_asd / np.sqrt(4 * self.df))[None]).astype(get_numpy_complex_dtype())

    def _create_datasets(self, f, N, store_noise):
        """Create the HDF5 layout read by MBHBDataset (shared by sample_and_store and obs builders)."""
        _np_real = get_numpy_dtype()
        _np_complex = get_numpy_complex_dtype()
        shape = (N, self.n_channels, self.n_freq_bins)
        ds = {
            "source_parameters": f.create_dataset("source_parameters", shape=(N, 11), dtype=_np_real),
            "bbhx_parameters": f.create_dataset("bbhx_parameters", shape=(N, 12), dtype=_np_real),
            "wave_fd": f.create_dataset("wave_fd", shape=shape, dtype=_np_complex),
        }
        for name in ("snr", "f_ISCO", "f_merger", "f_ring", "sigma", "f_cut"):
            ds[name] = f.create_dataset(name, shape=(N,), dtype=_np_real)
        if store_noise:
            ds["noise_fd"] = f.create_dataset("noise_fd", shape=shape, dtype=_np_complex)
        f.create_dataset("frequencies", data=self.freqs, dtype=_np_real)
        f.create_dataset("df", data=self.df, dtype=_np_real)
        f.create_dataset("asd", data=self.asd, dtype=_np_real)
        if self.noise_model is not None:
            self.noise_model.to_h5(f)

        f.attrs["freq_spacing"] = self.freq_spacing
        f.attrs["n_freq_bins"] = self.n_freq_bins
        f.attrs["fmin"] = self.fmin
        f.attrs["fmax"] = self.fmax
        f.attrs["psd_fmin_mask"] = self.psd_fmin_mask if self.psd_fmin_mask is not None else 0.0
        f.attrs["observation_duration_SI"] = self.obs_length
        f.attrs["observation_start_SI"] = self.t_obs_start_SI
        f.attrs["taper_w2"] = self.taper_w2
        # Record the spin sampling basis so the meaning of source_parameters
        # slots 2,3 is self-describing (chi1/chi2 vs chi_eff/chi_diff).
        # MaskRejectSampler wraps the real sampler in .base_sampler.
        _spin_sampler = getattr(self.sampler, "base_sampler", self.sampler)
        f.attrs["spin_param_basis"] = getattr(_spin_sampler, "spin_param_basis", "chi1chi2")
        return ds

    def _write_batch(self, ds, i, params, bbhx_params, wave_fd, noise_fd=None):
        """Write one batch at rows [i, i + B). params (11, B), bbhx_params (12, B), wave_fd (B, C, F)."""
        j = i + wave_fd.shape[0]
        bb = bbhx_params.T
        ds["source_parameters"][i:j] = params.T
        ds["bbhx_parameters"][i:j] = bb
        ds["wave_fd"][i:j] = wave_fd
        # SNR is matched-filter (waveform-only) rather than noisy-data SNR
        ds["snr"][i:j] = self.get_SNR_FD(wave_fd)
        ds["f_ISCO"][i:j] = (1.0 / np.pi) * np.sqrt(1.0 / 216.0) * 203025.44672808357 / (bb[:, 0] + bb[:, 1])
        trans = ajith_transition_frequencies(bb[:, 0], bb[:, 1])
        for name in ("f_merger", "f_ring", "sigma", "f_cut"):
            ds[name][i:j] = trans[name]
        if noise_fd is not None:
            ds["noise_fd"][i:j] = noise_fd

    # -----------------------------------------
    def save_info_yaml(self, filename: str = None, overwrite: bool = False, indent: int = 2):
        """Save simulation metadata as a YAML sidecar next to ``filename``."""
        if filename is None:
            yamlpath = os.path.join(ROOT_DIR, f"simulator_info_{int(os.times()[4])}.yaml")
        else:
            yamlpath = filename.removesuffix(".h5")
            if not yamlpath.lower().endswith(".yaml"):
                yamlpath = yamlpath + ".yaml"

        if os.path.exists(yamlpath) and not overwrite:
            raise FileExistsError(f"File '{yamlpath}' already exists. Pass overwrite=True to replace it.")

        def _convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.integer, np.floating, np.bool_)):
                return obj.item()
            if isinstance(obj, complex):
                return {"real": obj.real, "imag": obj.imag}
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj if isinstance(obj, (str, int, float, bool, type(None))) else str(obj)

        sik = self.info.get("sampler_init_kwargs", {})
        if "prior_bounds" in sik:
            conf_copy = copy.deepcopy(self.info.get("conf", {}))
            conf_copy["prior"] = copy.deepcopy(sik["prior_bounds"])
        else:
            conf_copy = self.info.get("conf", {})

        payload = {
            "conf": _convert(conf_copy),
            "sampler_init_kwargs": _convert(sik),
        }

        with open(yamlpath, "w") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False, indent=indent)

        return yamlpath


class DummySampler:
    def __init__(self, low=0.0, high=1.0):
        self.low = low
        self.high = high

    def sample(self, N):
        """Sample N sets of parameters (mu, sigma) from a uniform prior."""
        mu = np.random.uniform(self.low, self.high, size=(N, 1))
        sigma = np.random.uniform(self.low, self.high, size=(N, 1))
        z_samples = np.hstack((mu, sigma))
        return z_samples, z_samples  # Return z_samples for both parameters and tmnre_input


class DummySimulator:
    def __init__(self, sampler_init_kwargs):
        self.sampler = DummySampler(**sampler_init_kwargs)
        self.n_samples = 10  # Number of data points per line
        self.noise_std = 0.01  # Standard deviation of the fixed noise

    def generate_d_f(self, injection: np.array):
        """Generate data samples from a line with fixed noise.

        :param injection: Parameters (slope, intercept) for the line
        :type injection: np.array
        :return: Simulated data
        :rtype: np.array
        """
        n_examples = injection.shape[0]
        x = np.linspace(0, 1, self.n_samples)
        data_fd = np.zeros((n_examples, self.n_samples))
        for i in range(n_examples):
            slope, intercept = injection[i]
            y = slope * x + intercept
            data_fd[i] = y + np.random.normal(0, self.noise_std, self.n_samples)
        return data_fd

    def _sample(self, N=1):
        """Draw samples from the prior and generate data.

        :param N: Number of samples to generate
        :type N: int
        :return: z_samples, data_fd
        :rtype: dict
        """
        z_samples, tmnre_input = self.sampler.sample(N)
        data_fd = self.generate_d_f(z_samples)
        out_dict = {"parameters": tmnre_input, "data_fd": data_fd}
        return out_dict

    def sample_and_store(self, filename, N, batch_size=1000):
        """Sample N samples and store them in an HDF5 file.

        :param filename: Name of the file to store the samples
        :type filename: str
        :param N: Number of samples to generate
        :type N: int
        :param batch_size: Number of samples to generate in each batch
        :type batch_size: int
        """
        with h5py.File(filename, "a") as f:
            source_params = f.create_dataset("parameters", shape=(N, 2), dtype=np.float32)
            data_fd = f.create_dataset("data_fd", shape=(N, self.n_samples), dtype=np.float32)

            for i in tqdm(range(0, N, batch_size)):
                batch_end = min(i + batch_size, N)
                batch_size_actual = batch_end - i
                out = self._sample(batch_size_actual)
                z_samples = out["parameters"]
                data_fd_batch = out["data_fd"]
                source_params[i:batch_end] = z_samples
                data_fd[i:batch_end] = data_fd_batch
