import os

def resolve_path(path: str) -> str:
    """
    Resolves relative path gracefully regardless of whether CWD is the repo root
    ('OJT_Sign Language Guesture recognizer') or the subfolder ('Validation Approaches').
    """
    if not path or os.path.isabs(path):
        return path

    if os.path.exists(path):
        return path

    # If CWD is inside 'Validation Approaches', strip leading 'Validation Approaches/'
    if path.startswith("Validation Approaches/"):
        stripped = path[len("Validation Approaches/"):]
        if os.path.exists(stripped) or os.path.exists(os.path.dirname(stripped)):
            return stripped
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        alt_path = os.path.join(root_dir, stripped)
        return alt_path

    # Check relative to root_dir of Validation Approaches
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    alt_path = os.path.join(root_dir, path)
    if os.path.exists(alt_path) or os.path.exists(os.path.dirname(alt_path)):
        return alt_path

    return path
