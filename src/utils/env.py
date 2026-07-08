import importlib
import logging
import subprocess
import sys

logger = logging.getLogger(__name__)


def stage(func):
    def wrapper(*args, **kwargs):
        logger.info(f"{'=' * 60}")
        logger.info(f"STAGE: {func.__name__.replace('_', ' ').title()}")
        logger.info(f"{'=' * 60}")
        return func(*args, **kwargs)

    return wrapper


def setup_environment():
    logger.info("Checking Python version...")
    v = sys.version_info
    if not (v.major == 3 and v.minor >= 12):
        raise RuntimeError(f"Need Python >= 3.12, got {v.major}.{v.minor}")

    logger.info("Checking spaCy model...")
    try:
        import spacy

        spacy.load("de_core_news_sm")
        logger.info("  ✓ de_core_news_sm loaded")
    except OSError:
        logger.warning("  ✗ de_core_news_sm not found, will download")
        subprocess.run([sys.executable, "-m", "spacy", "download", "de_core_news_sm"])

    from src.config import get_device, is_macos

    device = get_device()
    logger.info(f"Detected device: {device}")

    if device == "cuda":
        logger.info("Checking vLLM (CUDA detected)...")
        if importlib.util.find_spec("vllm") is not None:
            logger.info("  ✓ vLLM available")
        else:
            logger.warning("  ✗ vLLM not found. Falling back to Ollama.")
            try:
                subprocess.run(["ollama", "--version"], capture_output=True, check=True)
                logger.info("  ✓ Ollama found (fallback)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                logger.warning("  ✗ Ollama not found either.")
    elif device == "mps" or is_macos():
        logger.info("Checking MLX (MPS detected)...")
        if importlib.util.find_spec("mlx_lm") is not None:
            logger.info("  ✓ MLX available")
        else:
            logger.warning("  ✗ MLX not found. Falling back to Ollama.")
            try:
                subprocess.run(["ollama", "--version"], capture_output=True, check=True)
                logger.info("  ✓ Ollama found (fallback)")
            except (subprocess.CalledProcessError, FileNotFoundError):
                logger.warning("  ✗ Ollama not found either.")
    else:
        logger.info("Checking Ollama (CPU)...")
        try:
            subprocess.run(["ollama", "--version"], capture_output=True, check=True)
            logger.info("  ✓ Ollama found")
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning(
                "  ✗ Ollama not found. Some AI generation features may be unavailable."
            )

    logger.info("Environment check complete!")
