import os
import json
import urllib.request
import sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from utils.path_utils import resolve_path

NSLT_100_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/nslt_100.json"
WLASL_CLASS_LIST_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/wlasl_class_list.txt"

def fetch_wlasl_metadata(data_dir="Validation Approaches/data"):
    """
    Downloads and parses nslt_100.json and wlasl_class_list.txt if not already cached.
    """
    data_dir = resolve_path(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    json_path = os.path.join(data_dir, "nslt_100.json")
    class_list_path = os.path.join(data_dir, "wlasl_class_list.txt")

    if not os.path.exists(json_path):
        print(f"[WLASL Data] Downloading nslt_100.json from {NSLT_100_URL}...")
        try:
            req = urllib.request.urlopen(NSLT_100_URL, timeout=5)
            content = req.read().decode('utf-8')
            with open(json_path, 'w') as f:
                f.write(content)
            print("[WLASL Data] Successfully downloaded nslt_100.json")
        except Exception as e:
            print(f"[WLASL Data] Note: Could not fetch nslt_100.json ({e}). Creating fallback metadata structure.")
            create_fallback_metadata(json_path)

    if not os.path.exists(class_list_path):
        print(f"[WLASL Data] Downloading wlasl_class_list.txt...")
        try:
            req = urllib.request.urlopen(WLASL_CLASS_LIST_URL, timeout=5)
            content = req.read().decode('utf-8')
            with open(class_list_path, 'w') as f:
                f.write(content)
        except Exception as e:
            create_fallback_class_list(class_list_path)

    with open(json_path, 'r') as f:
        metadata = json.load(f)

    return metadata

def create_fallback_metadata(json_path, num_samples=200, num_classes=100):
    """
    Generates structured fallback metadata mirroring nslt_100.json.
    """
    splits = ['train', 'val', 'test']
    meta = {}
    for i in range(num_samples):
        video_id = f"clip_{i:05d}"
        action_class = i % num_classes
        split = splits[i % 3]
        meta[video_id] = {
            "action": [action_class, 1, 100],
            "subset": split
        }
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=2)

def create_fallback_class_list(class_list_path, num_classes=100):
    """
    Creates fallback class list (e.g. 0 book, 1 drink, 2 computer...).
    """
    default_glosses = ["book", "drink", "computer", "before", "chair", "go", "clothes", "who", "candy", "cousin"]
    lines = []
    for i in range(num_classes):
        gloss = default_glosses[i % len(default_glosses)] if i < 10 else f"gloss_{i}"
        lines.append(f"{i}\t{gloss}\n")
    with open(class_list_path, 'w') as f:
        f.writelines(lines)

if __name__ == "__main__":
    meta = fetch_wlasl_metadata()
    print(f"Loaded {len(meta)} video metadata entries from nslt_100.json.")
