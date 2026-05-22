import os
import pandas as pd
import requests
from tqdm import tqdm
import humanize

# ================= CONFIG =================
BASE_URL = "https://physionet.org/files/mimic-cxr/2.1.0/files"
CSV_PATH = "data/raw/mimic_all.csv"
SAVE_DIR = "data/raw/mimic_live"

COOKIES_FILE = "cookies.txt"

PATIENTS = [
10000032,10000764,10000898,10000935,10000980,10001038,10001122,10001176,
10001217,10001401,10001851,10001884,10002013,10002131,10002157,10002177,
10002221,10002428,10002430,10002557,10002559,10002661,10002804,10002930,
10003019,10003052,10003255,10003299,10003400,10003412,10003502,10003637,
10003956,10004235,10004322,10040221,10040284,10040602,10040604,10040622,
10040631,10040721,10040768,10040884,10041196,10041312,10041408,10041918,
10042037,10042350,10042615,10042769,10042810,10042998,
10531529,10531660,10531667,10531678,10531754,10532326,10532466,10532674,
10532853,10533062,10533101,10533175,10533489,10533554,10533811,10533970,
10534001,10534245,10534438,
10726681,10726866,10727301,10727582,10727938,10728002,10728052,10728419,
10728720,10729176,10729252,10729873,10729894,10730043,10730067,10730358,
10730614
]

MAX_PER_PATIENT = 25
# ==========================================

os.makedirs(SAVE_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df = df[df["subject_id"].isin(PATIENTS)]

print(f"Total rows: {len(df)}")

# ===== LOAD COOKIES =====
session = requests.Session()

def load_cookies(file):
    cookies = {}
    with open(file, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            cookies[parts[5]] = parts[6]
    return cookies

session.cookies.update(load_cookies(COOKIES_FILE))

# ========================

def download_with_progress(url, path, name):
    try:
        r = session.get(url, stream=True)

        if r.status_code != 200:
            print(f"❌ FAILED {name} (status {r.status_code})")
            return False

        if "text/html" in r.headers.get("Content-Type", ""):
            print(f"❌ AUTH FAILED {name}")
            return False

        total_size = int(r.headers.get("content-length", 0))

        with open(path, "wb") as f, tqdm(
            desc=name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:

            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

        print(f"✅ DONE {name} ({humanize.naturalsize(total_size)})")
        return True

    except Exception as e:
        print(f"❌ ERROR {name}: {e}")
        return False


success = 0
fail = 0

print("\nStarting downloads...\n")

for patient in PATIENTS:

    sub_df = df[df["subject_id"] == patient].head(MAX_PER_PATIENT)

    for _, row in sub_df.iterrows():

        sid = row["subject_id"]
        stid = row["study_id"]
        did = row["dicom_id"]

        subject = f"p{sid}"
        study = f"s{stid}"
        prefix = subject[:3]

        url = f"{BASE_URL}/{prefix}/{subject}/{study}/{did}.dcm"

        folder = os.path.join(SAVE_DIR, prefix, subject, study)
        os.makedirs(folder, exist_ok=True)

        path = os.path.join(folder, f"{did}.dcm")

        if os.path.exists(path):
            continue

        name = f"{did}.dcm"

        ok = download_with_progress(url, path, name)

        if ok:
            success += 1
        else:
            fail += 1

print("\n====================")
print(f"Downloaded: {success}")
print(f"Failed: {fail}")
print("====================")