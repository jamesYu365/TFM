"""Prepare TALENT-Large from the publisher's public NJU Box mirror."""

import concurrent.futures
import fcntl
import json
from pathlib import Path
from urllib.parse import urlencode

import requests

from tfm.data.prepare import retry_network
from tfm.io import sha256, write_json
from tfm.paths import Paths

BASE = "https://box.nju.edu.cn"
SHARE = "b7b23a19ee054aaba7b6"
LARGE_PATH = "/datasets-talent-large/"


def list_directory(path):
    def get():
        response = requests.get(
            f"{BASE}/api/v2.1/share-links/{SHARE}/dirents/", params={"path": path}, timeout=30
        )
        response.raise_for_status()
        return response.json()["dirent_list"]

    return retry_network(get, path)


def download_file(entry, destination):
    destination = Path(destination)
    partial = destination.with_suffix(destination.suffix + ".partial")
    url = f"{BASE}/d/{SHARE}/files/?" + urlencode({"p": entry["file_path"], "dl": "1"})

    def get():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > entry["size"]:
            raise ValueError(f"Partial file exceeds source size: {destination}")
        if offset == entry["size"]:
            return
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            if response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected HTTP range response")
            with partial.open("ab" if append else "wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        if partial.stat().st_size != entry["size"]:
            raise requests.exceptions.ChunkedEncodingError("Downloaded file is truncated")

    retry_network(get, entry["file_path"], attempts=12)
    digest = sha256(partial)
    partial.rename(destination)
    return digest


def prepare_large(tasks, execute):
    root = Paths.resolve().data / "talent/large"
    folders = list_directory(LARGE_PATH)
    if tasks:
        folders = [f for f in folders if f.get("folder_name") in tasks]
        if {f["folder_name"] for f in folders} != set(tasks):
            raise ValueError("Unknown TALENT-Large task")

    def inspect(folder):
        files = [
            f
            for f in list_directory(folder["folder_path"])
            if not f["is_dir"]
            and (f["file_name"].endswith(".npy") or f["file_name"] == "info.json")
        ]
        return folder, files

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        plans = list(pool.map(inspect, folders))
    print(
        json.dumps(
            {
                "source": BASE,
                "tasks": [f["folder_name"] for f, _ in plans],
                "bytes": sum(e["size"] for _, files in plans for e in files),
                "execute": execute,
            }
        ),
        flush=True,
    )
    if not execute:
        return
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "source-plan.json",
        [{"task": f["folder_name"], "files": files} for f, files in plans],
    )

    def prepare(plan):
        folder, files = plan
        out = root / folder["folder_name"]
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prepare_locked(out, folder, files)

    def prepare_locked(out, folder, files):
        receipt_path = out / "receipt.json"
        receipt = (
            json.loads(receipt_path.read_text())
            if receipt_path.exists()
            else {
                "source": f"{BASE}/d/{SHARE}/",
                "files": {},
                "status": "partial",
            }
        )
        for entry in files:
            name = entry["file_name"]
            if Path(name).name != name:
                raise ValueError("Unexpected source filename")
            path = out / name
            previous = receipt["files"].get(name)
            if path.exists():
                if previous and previous["source"] == entry and sha256(path) == previous["sha256"]:
                    continue
                raise FileExistsError(f"Existing resource differs from receipt: {path}")
            digest = download_file(entry, path)
            receipt["files"][name] = {"source": entry, "sha256": digest}
            write_json(receipt_path, receipt)
        receipt["status"] = "completed"
        write_json(receipt_path, receipt)
        print("TALENT-Large completed:", folder["folder_name"], flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare, plans))
