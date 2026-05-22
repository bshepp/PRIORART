"""
CMB Domain Plugin

Specialized for Cosmic Microwave Background analysis.

Provides power spectrum, statistical, and polarization analysis pipelines.
"""

from typing import List, Dict, Any, Callable, Optional, Tuple
import numpy as np

from priorart.core.plugin import (
    DomainPlugin,
    Pipeline,
    MethodCategory,
    Method,
)


# =============================================================================
# POWER SPECTRUM METHODS
# =============================================================================

def compute_power_spectrum(image: np.ndarray, n_bins: int = 20, **kwargs) -> np.ndarray:
    """Compute angular power spectrum from 2D map."""
    image = np.nan_to_num(image, nan=0)
    
    # FFT
    fft = np.fft.fft2(image)
    fft_shift = np.fft.fftshift(fft)
    power = np.abs(fft_shift)**2
    
    # Radial binning
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    center_y, center_x = image.shape[0] // 2, image.shape[1] // 2
    r = np.sqrt((y - center_y)**2 + (x - center_x)**2)
    
    max_r = min(image.shape) // 2
    bins = np.linspace(0, max_r, n_bins + 1)
    spectrum = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (r >= bins[i]) & (r < bins[i+1])
        if np.sum(mask) > 0:
            spectrum[i] = np.mean(power[mask])
    
    return spectrum


def compute_spectral_index(image: np.ndarray, **kwargs) -> np.ndarray:
    """Compute spectral index (power law slope)."""
    spectrum = compute_power_spectrum(image, n_bins=20)
    spectrum = np.maximum(spectrum, 1e-10)
    log_spectrum = np.log(spectrum)
    
    x = np.arange(len(spectrum))
    valid = np.isfinite(log_spectrum) & (spectrum > 0)
    
    if np.sum(valid) < 2:
        return np.array([0.0])
    
    slope = np.polyfit(x[valid], log_spectrum[valid], 1)[0]
    return np.array([slope])


# Feature names for power spectrum features
POWER_SPECTRUM_FEATURES = ['cl_low', 'cl_mid', 'cl_high', 'spectral_slope', 
                           'spectral_curvature', 'peak_ell']


def compute_power_spectrum_features(
    image: np.ndarray,
    features: Optional[List[str]] = None,
    n_bins: int = 10,
    **kwargs
) -> np.ndarray:
    """
    Compute power spectrum features for embedding.
    
    Args:
        image: 2D temperature patch
        features: List of features to compute (default: all)
        n_bins: Number of ell bins
        
    Returns:
        Feature vector
    """
    if features is None:
        features = POWER_SPECTRUM_FEATURES
    
    image = np.nan_to_num(image, nan=0)
    
    # Compute power spectrum
    fft2 = np.fft.fft2(image)
    power2d = np.abs(fft2) ** 2
    power2d = np.fft.fftshift(power2d)
    
    # Create ell grid
    ny, nx = image.shape
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    ky = np.fft.fftshift(ky)
    kx = np.fft.fftshift(kx)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    k_mag = np.sqrt(kx_grid**2 + ky_grid**2)
    
    # Convert to ell (angular wavenumber)
    ell = k_mag * nx
    
    # Azimuthal average
    max_ell = np.max(ell)
    ell_bins = np.linspace(0, max_ell, n_bins + 1)
    ell_centers = (ell_bins[:-1] + ell_bins[1:]) / 2
    
    cl = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (ell >= ell_bins[i]) & (ell < ell_bins[i+1])
        if np.sum(mask) > 0:
            cl[i] = np.mean(power2d[mask])
    
    # Avoid log of zero
    cl_safe = np.maximum(cl, 1e-30)
    ell_safe = np.maximum(ell_centers, 1e-10)
    
    result = []
    
    if 'cl_low' in features:
        # Low-ell power (large scales)
        low_idx = len(cl) // 3
        result.append(np.mean(cl[:low_idx]) if low_idx > 0 else 0)
    
    if 'cl_mid' in features:
        # Mid-ell power
        low_idx = len(cl) // 3
        high_idx = 2 * len(cl) // 3
        result.append(np.mean(cl[low_idx:high_idx]) if high_idx > low_idx else 0)
    
    if 'cl_high' in features:
        # High-ell power (small scales)
        high_idx = 2 * len(cl) // 3
        result.append(np.mean(cl[high_idx:]) if high_idx < len(cl) else 0)
    
    if 'spectral_slope' in features:
        # Power-law slope: Cl ~ ell^slope
        log_ell = np.log(ell_safe[1:])  # Skip ell=0
        log_cl = np.log(cl_safe[1:])
        if len(log_ell) > 1:
            slope = np.polyfit(log_ell, log_cl, 1)[0]
            result.append(slope)
        else:
            result.append(0)
    
    if 'spectral_curvature' in features:
        # Second derivative of log(Cl)
        log_cl = np.log(cl_safe)
        if len(log_cl) > 2:
            d2 = np.gradient(np.gradient(log_cl))
            result.append(np.mean(d2))
        else:
            result.append(0)
    
    if 'peak_ell' in features:
        # ell at peak power
        peak_idx = np.argmax(cl)
        result.append(ell_centers[peak_idx])
    
    return np.array(result, dtype=np.float32)


def get_power_spectrum_dim(features: Optional[List[str]] = None) -> int:
    """Get dimension of power spectrum feature vector."""
    if features is None:
        features = POWER_SPECTRUM_FEATURES
    return len(features)


def get_power_spectrum_labels(features: Optional[List[str]] = None) -> List[str]:
    """Get labels for power spectrum features."""
    if features is None:
        features = POWER_SPECTRUM_FEATURES
    return features.copy()


# =============================================================================
# STATISTICAL METHODS  
# =============================================================================

def compute_basic_stats(image: np.ndarray, **kwargs) -> np.ndarray:
    """Compute basic statistical moments."""
    flat = image.flatten()
    return np.array([
        np.mean(flat),
        np.std(flat),
        np.min(flat),
        np.max(flat),
    ])


def compute_higher_moments(image: np.ndarray, **kwargs) -> np.ndarray:
    """Compute skewness and kurtosis."""
    flat = image.flatten()
    mean = np.mean(flat)
    std = np.std(flat)
    
    if std == 0:
        return np.array([0.0, 0.0])
    
    centered = (flat - mean) / std
    skewness = np.mean(centered**3)
    kurtosis = np.mean(centered**4) - 3  # Excess kurtosis
    
    return np.array([skewness, kurtosis])


def compute_minkowski_functionals(image: np.ndarray, n_thresholds: int = 10, **kwargs) -> np.ndarray:
    """Compute Minkowski functionals at multiple thresholds."""
    thresholds = np.percentile(image, np.linspace(10, 90, n_thresholds))
    areas = np.zeros(n_thresholds)
    
    for i, thresh in enumerate(thresholds):
        areas[i] = np.mean(image > thresh)
    
    return areas


# Feature names for statistical features
STATISTICAL_FEATURES = ['mean', 'std', 'skewness', 'kurtosis', 
                        'min_temp', 'max_temp', 'gradient_mean', 'gradient_std']


def compute_statistical_features(
    image: np.ndarray,
    features: Optional[List[str]] = None,
    **kwargs
) -> np.ndarray:
    """
    Compute statistical features for a CMB patch.
    
    Args:
        image: 2D temperature patch
        features: List of features to compute (default: all)
        
    Returns:
        Feature vector
    """
    if features is None:
        features = STATISTICAL_FEATURES
    
    image = np.nan_to_num(image, nan=0)
    flat = image.flatten()
    
    result = []
    
    if 'mean' in features:
        result.append(np.mean(flat))
    
    if 'std' in features:
        result.append(np.std(flat))
    
    if 'skewness' in features:
        mean = np.mean(flat)
        std = np.std(flat)
        if std > 0:
            centered = (flat - mean) / std
            result.append(float(np.mean(centered**3)))
        else:
            result.append(0.0)
    
    if 'kurtosis' in features:
        mean = np.mean(flat)
        std = np.std(flat)
        if std > 0:
            centered = (flat - mean) / std
            result.append(float(np.mean(centered**4) - 3))
        else:
            result.append(0.0)
    
    if 'min_temp' in features:
        result.append(np.min(flat))
    
    if 'max_temp' in features:
        result.append(np.max(flat))
    
    if 'gradient_mean' in features or 'gradient_std' in features:
        # Compute gradient magnitude
        gy, gx = np.gradient(image)
        grad_mag = np.sqrt(gx**2 + gy**2)
        
        if 'gradient_mean' in features:
            result.append(np.mean(grad_mag))
        if 'gradient_std' in features:
            result.append(np.std(grad_mag))
    
    return np.array(result, dtype=np.float32)


def get_statistical_dim(features: Optional[List[str]] = None) -> int:
    """Get dimension of statistical feature vector."""
    if features is None:
        features = STATISTICAL_FEATURES
    return len(features)


def get_statistical_labels(features: Optional[List[str]] = None) -> List[str]:
    """Get labels for statistical features."""
    if features is None:
        features = STATISTICAL_FEATURES
    return features.copy()


# =============================================================================
# POLARIZATION METHODS
# =============================================================================

POLARIZATION_FEATURES = ['pol_fraction', 'pol_angle_mean', 'pol_angle_std',
                         'e_power', 'b_power', 'eb_ratio']


def compute_qu_to_eb(q_patch: np.ndarray, u_patch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert Q, U to E, B modes using flat-sky approximation.
    
    Args:
        q_patch: Stokes Q patch
        u_patch: Stokes U patch
        
    Returns:
        Tuple of (E_mode, B_mode) patches
    """
    # FFT of Q and U
    q_fft = np.fft.fft2(q_patch)
    u_fft = np.fft.fft2(u_patch)
    
    # k-space coordinates
    ny, nx = q_patch.shape
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    
    # Polarization angle in k-space
    phi_k = np.arctan2(ky_grid, kx_grid)
    
    # E and B modes
    cos2phi = np.cos(2 * phi_k)
    sin2phi = np.sin(2 * phi_k)
    
    e_fft = q_fft * cos2phi + u_fft * sin2phi
    b_fft = -q_fft * sin2phi + u_fft * cos2phi
    
    # Back to real space
    e_mode = np.real(np.fft.ifft2(e_fft))
    b_mode = np.real(np.fft.ifft2(b_fft))
    
    return e_mode, b_mode


def compute_polarization_features(
    q_patch: np.ndarray,
    u_patch: np.ndarray,
    t_patch: Optional[np.ndarray] = None,
    features: Optional[List[str]] = None,
    **kwargs
) -> np.ndarray:
    """
    Compute polarization features.
    
    Args:
        q_patch: Stokes Q patch
        u_patch: Stokes U patch
        t_patch: Temperature patch (optional, for pol fraction)
        features: List of features to compute (default: all)
        
    Returns:
        Feature vector
    """
    if features is None:
        features = POLARIZATION_FEATURES
    
    q_patch = np.nan_to_num(q_patch, nan=0)
    u_patch = np.nan_to_num(u_patch, nan=0)
    
    result = []
    
    # Polarization intensity
    p = np.sqrt(q_patch**2 + u_patch**2)
    
    # Polarization angle
    pol_angle = 0.5 * np.arctan2(u_patch, q_patch)
    
    if 'pol_fraction' in features:
        if t_patch is not None:
            t_patch = np.nan_to_num(t_patch, nan=1)
            frac = np.mean(p / (np.abs(t_patch) + 1e-10))
        else:
            frac = np.mean(p)
        result.append(frac)
    
    if 'pol_angle_mean' in features:
        result.append(np.mean(pol_angle))
    
    if 'pol_angle_std' in features:
        result.append(np.std(pol_angle))
    
    # E/B decomposition
    if any(f in features for f in ['e_power', 'b_power', 'eb_ratio']):
        e_mode, b_mode = compute_qu_to_eb(q_patch, u_patch)
        e_power = np.var(e_mode)
        b_power = np.var(b_mode)
        
        if 'e_power' in features:
            result.append(e_power)
        if 'b_power' in features:
            result.append(b_power)
        if 'eb_ratio' in features:
            ratio = e_power / (b_power + 1e-10) if b_power > 0 else 0
            result.append(ratio)
    
    return np.array(result, dtype=np.float32)


def get_polarization_dim(features: Optional[List[str]] = None) -> int:
    """Get dimension of polarization feature vector."""
    if features is None:
        features = POLARIZATION_FEATURES
    return len(features)


def get_polarization_labels(features: Optional[List[str]] = None) -> List[str]:
    """Get labels for polarization features."""
    if features is None:
        features = POLARIZATION_FEATURES
    return features.copy()


# =============================================================================
# PLUGIN DEFINITION
# =============================================================================

def _build_spectrum_category() -> MethodCategory:
    """Build power spectrum category."""
    category = MethodCategory(
        name='spectrum',
        description='Power spectrum analysis for CMB maps'
    )
    
    category.register(Method(
        name='power_spectrum',
        func=compute_power_spectrum,
        category='spectrum',
        default_params={'n_bins': 20},
        param_ranges={'n_bins': [10, 20, 50]},
        description='Angular power spectrum Cl'
    ))
    
    category.register(Method(
        name='spectral_index',
        func=compute_spectral_index,
        category='spectrum',
        description='Power law spectral index'
    ))
    
    return category


def _build_statistics_category() -> MethodCategory:
    """Build statistics category."""
    category = MethodCategory(
        name='statistics',
        description='Statistical analysis of CMB fluctuations'
    )
    
    category.register(Method(
        name='basic_stats',
        func=compute_basic_stats,
        category='statistics',
        description='Mean, std, min, max'
    ))
    
    category.register(Method(
        name='higher_moments',
        func=compute_higher_moments,
        category='statistics',
        description='Skewness and kurtosis'
    ))
    
    category.register(Method(
        name='minkowski',
        func=compute_minkowski_functionals,
        category='statistics',
        default_params={'n_thresholds': 10},
        param_ranges={'n_thresholds': [5, 10, 20]},
        description='Minkowski functionals'
    ))
    
    return category


class CMBPlugin(DomainPlugin):
    """CMB domain plugin for cosmological analysis."""
    
    @property
    def name(self) -> str:
        return "cmb"
    
    @property
    def description(self) -> str:
        return "Cosmic Microwave Background analysis - power spectrum, statistics, polarization"
    
    def get_pipelines(self) -> List[Pipeline]:
        spectrum_category = _build_spectrum_category()
        stats_category = _build_statistics_category()
        
        spectrum_pipeline = Pipeline(
            name='spectrum',
            description='Power spectrum analysis',
            stages=[spectrum_category]
        )
        
        stats_pipeline = Pipeline(
            name='statistics',
            description='Statistical analysis',
            stages=[stats_category]
        )
        
        full_pipeline = Pipeline(
            name='full_analysis',
            description='Spectrum + Statistics',
            stages=[spectrum_category, stats_category]
        )
        
        return [spectrum_pipeline, stats_pipeline, full_pipeline]
    
    def get_generators(self) -> Dict[str, Callable]:
        return {
            'gaussian_cmb': generate_gaussian_cmb,
            'polarized_cmb': generate_polarized_cmb,
        }


def generate_gaussian_cmb(size: int = 256, scale: float = 1.0) -> np.ndarray:
    """Generate Gaussian random CMB-like field."""
    # Generate power spectrum: Cl ~ l^-2 approximately
    k = np.fft.fftfreq(size)
    kx, ky = np.meshgrid(k, k)
    k_mag = np.sqrt(kx**2 + ky**2)
    k_mag[0, 0] = 1  # Avoid division by zero
    
    power = 1 / (k_mag**2 + 0.01)
    power[0, 0] = 0  # No DC component
    
    # Random phases
    phases = np.random.uniform(0, 2*np.pi, (size, size))
    fft_field = np.sqrt(power) * np.exp(1j * phases)
    
    field = np.real(np.fft.ifft2(fft_field))
    return field * scale


def generate_polarized_cmb(
    size: int = 256, 
    scale: float = 1.0,
    pol_fraction: float = 0.1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Gaussian CMB with polarization (T, Q, U).
    
    Args:
        size: Map size in pixels
        scale: Temperature amplitude scale
        pol_fraction: Polarization fraction relative to T
        
    Returns:
        Tuple of (T, Q, U) maps
    """
    # Generate T map
    t_map = generate_gaussian_cmb(size, scale)
    
    # Generate E-mode (correlated with T gradient)
    gy, gx = np.gradient(t_map)
    grad_angle = np.arctan2(gy, gx)
    
    # E-mode follows gradient direction
    e_amp = pol_fraction * np.sqrt(gx**2 + gy**2)
    
    # Add some random B-mode (much weaker)
    b_map = generate_gaussian_cmb(size, scale * pol_fraction * 0.1)
    
    # Convert E, B to Q, U
    # Q = E*cos(2*theta) - B*sin(2*theta)
    # U = E*sin(2*theta) + B*cos(2*theta)
    cos2a = np.cos(2 * grad_angle)
    sin2a = np.sin(2 * grad_angle)
    
    q_map = e_amp * cos2a - b_map * sin2a
    u_map = e_amp * sin2a + b_map * cos2a
    
    return t_map, q_map, u_map


# Plugin instance
PLUGIN = CMBPlugin()

def get_plugin() -> DomainPlugin:
    return PLUGIN
