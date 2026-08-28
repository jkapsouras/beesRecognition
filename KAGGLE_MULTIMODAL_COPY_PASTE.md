# Kaggle multimodal experiment — single cell

Στο Kaggle επίλεξε GPU **T4**, σύνδεσε το Dataset με τις 1.444 εικόνες και
δημιούργησε Secret με όνομα `GITHUB_TOKEN` και read-only πρόσβαση στο private
repository. Κάνε restart το session και επικόλλησε την παρακάτω μοναδική
κυψέλη:

```python
import base64, shutil, subprocess, sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient

REPO = "jkapsouras/beesRecognition"
repo_dir = Path("/kaggle/working/beesRecognition")
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
if not token:
    raise RuntimeError("Missing Kaggle Secret GITHUB_TOKEN")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
clone = subprocess.run(
    ["git", "-c", f"http.extraHeader=Authorization: Basic {auth}",
     "clone", "--depth", "1", f"https://github.com/{REPO}.git", str(repo_dir)],
    text=True, capture_output=True,
)
del token, auth
if clone.returncode:
    raise RuntimeError("Git clone failed:\n" + clone.stderr)
print("Commit:", subprocess.check_output(
    ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
).strip())
subprocess.run(
    [sys.executable, str(repo_dir / "kaggle_run_multimodal.py")], check=True
)
```

Το πλήρες πείραμα παράγει το αρχείο:

```text
/kaggle/working/bees_multimodal_complete.zip
```

Για σύντομο τεχνικό έλεγχο πριν από το πλήρες run, πρόσθεσε `"--quick"` στο
τελευταίο command. Το quick run ελέγχει τα δύο base models αλλά δεν εκτελεί το
fusion, επειδή αυτό απαιτεί πλήρεις OOF προβλέψεις και από τα πέντε folds.
