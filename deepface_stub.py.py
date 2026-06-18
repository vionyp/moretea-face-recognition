"""
Lightweight stub for `deepface` to silence static analyzer when the real
`deepface` package is not installed. This stub intentionally raises a
clear ImportError at runtime to prompt installation. It is *only* intended
for development/editor use; remove it when the real package is installed.
"""

class DeepFace:
    @staticmethod
    def represent(img, model_name=None, enforce_detection=True, **kwargs):
        raise ImportError(
            "The 'deepface' package is not installed.\n"
            "Install it with: pip install deepface\n"
            "This is a stub module present to silence editor/linter warnings."
        )

    @staticmethod
    def analyze(img, actions=None, enforce_detection=True, **kwargs):
        raise ImportError(
            "The 'deepface' package is not installed.\n"
            "Install it with: pip install deepface\n"
            "This is a stub module present to silence editor/linter warnings."
        )

    @staticmethod
    def detectFace(img, detector_backend='opencv', **kwargs):
        raise ImportError(
            "The 'deepface' package is not installed.\n"
            "Install it with: pip install deepface\n"
            "This is a stub module present to silence editor/linter warnings."
        )

# Also expose module-level names commonly used
DeepFace = DeepFace

def represent(*args, **kwargs):
    return DeepFace.represent(*args, **kwargs)

def analyze(*args, **kwargs):
    return DeepFace.analyze(*args, **kwargs)

def detectFace(*args, **kwargs):
    return DeepFace.detectFace(*args, **kwargs)
