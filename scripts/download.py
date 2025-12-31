import gdown
import os

FOLDER_ID = "1fVCkVFHBCKq7jLy5FoPjqJEZ_PMOD9PS"
OUTPUT_DIR = "models"

def download_models():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("📥 Downloading models from Google Drive...")
    gdown.download_folder(
        id=FOLDER_ID,
        output=OUTPUT_DIR,
        quiet=False,
        use_cookies=False
    )

    print("✅ All models downloaded successfully!")
    print(f"📁 Models saved in: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    download_models()
