"""Source archive handling for the mixed English–Chinese dataset."""

import json
import os
import shutil
import subprocess
from urllib.error import URLError
from urllib.request import urlopen


def write_source_manifest(output, manifest):
    # mixed-v1 records the digest of the source manifests originally serialized on Windows.
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\r\n")


def download_archive(url, path):
    print(f"Downloading {url}", flush=True)
    try:
        with urlopen(url, timeout=180) as response, path.open("wb") as file:
            shutil.copyfileobj(response, file, 1024 * 1024)
    except URLError:
        # On Windows, Schannel can use the OS certificate chain when urllib cannot.
        curl = shutil.which("curl.exe") if os.name == "nt" else None
        if curl is None:
            raise
        subprocess.run([curl, "--ssl-revoke-best-effort", "--fail", "--location", "--retry", "2",
                        "--output", str(path), url], check=True)
