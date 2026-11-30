"""Download the public crop recommendation CSV into data/."""
from pathlib import Path
from urllib.request import Request, urlopen

URL = (
    "https://raw.githubusercontent.com/PAIshanMadusha/"
    "crop-recommendation-model/main/dataset/Crop_recommendation.csv"
)
DEST = Path(__file__).parent / "data" / "Crop_recommendation.csv"

def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1000:
        print(f"Dataset already exists: {DEST}")
        return
    request = Request(URL, headers={"User-Agent": "CropRecommendationAcademicProject/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            content = response.read()
        if not content.startswith(b"N,P,K,"):
            raise ValueError("Downloaded file did not look like the expected CSV.")
        DEST.write_bytes(content)
        print(f"Downloaded dataset to: {DEST}")
        print(f"File size: {len(content):,} bytes")
    except Exception as exc:
        print(f"Automatic download failed: {exc}")
        print("Download the CSV manually from:")
        print("https://github.com/PAIshanMadusha/crop-recommendation-model/blob/main/dataset/Crop_recommendation.csv")
        print(f"Save it as: {DEST}")

if __name__ == "__main__":
    main()
