"""Standalone Python port of C3HLM (Wang et al., IEEE TGRS 2024) with CPU & PyTorch CUDA backends."""

try:
    from .airlight import estimate_airlight, quantize_wu_min_variance, vote_2d_chunked
    from .color_space import imadjust_matlab, lab2srgb_icc, rgb2gray_matlab, srgb2lab_icc
    from .core import CCCBLSHL, C3HLMConfig, C3HLMResult, c3hlm_restore, cccblshl_core, kmeans_2d_ckdtree
    from .grayscale_remapping import grayscale_remapping
    from .resize_utils import (
        NonRGBImageError,
        load_rgb_image,
        matlab_imresize_size,
        resize_bicubic_float,
        resize_bicubic_uint8,
        save_png,
        save_png_from_float,
    )
    from .wls import WLSResult, build_wls_system, wls_optimization
except ImportError:
    from airlight import estimate_airlight, quantize_wu_min_variance, vote_2d_chunked
    from color_space import imadjust_matlab, lab2srgb_icc, rgb2gray_matlab, srgb2lab_icc
    from core import CCCBLSHL, C3HLMConfig, C3HLMResult, c3hlm_restore, cccblshl_core, kmeans_2d_ckdtree
    from grayscale_remapping import grayscale_remapping
    from resize_utils import (
        NonRGBImageError,
        load_rgb_image,
        matlab_imresize_size,
        resize_bicubic_float,
        resize_bicubic_uint8,
        save_png,
        save_png_from_float,
    )
    from wls import WLSResult, build_wls_system, wls_optimization

try:
    try:
        from .gpu_core import c3hlm_restore_gpu, resolve_gpu_device
    except ImportError:
        from gpu_core import c3hlm_restore_gpu, resolve_gpu_device
    _HAS_GPU_MODULE = True
except ImportError:
    c3hlm_restore_gpu = None  # type: ignore[assignment]
    resolve_gpu_device = None  # type: ignore[assignment]
    _HAS_GPU_MODULE = False

__all__ = [
    "CCCBLSHL",
    "C3HLMConfig",
    "C3HLMResult",
    "NonRGBImageError",
    "WLSResult",
    "build_wls_system",
    "c3hlm_restore",
    "c3hlm_restore_gpu",
    "cccblshl_core",
    "estimate_airlight",
    "grayscale_remapping",
    "imadjust_matlab",
    "kmeans_2d_ckdtree",
    "lab2srgb_icc",
    "load_rgb_image",
    "matlab_imresize_size",
    "quantize_wu_min_variance",
    "resize_bicubic_float",
    "resize_bicubic_uint8",
    "resolve_gpu_device",
    "rgb2gray_matlab",
    "save_png",
    "save_png_from_float",
    "srgb2lab_icc",
    "vote_2d_chunked",
    "wls_optimization",
]
