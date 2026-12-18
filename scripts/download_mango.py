# /// script
# requires-python = ">=3.11"
# dependencies = ["python-irodsclient"]
# ///
"""Download one ManGO (KU Leuven iRODS) collection to a local folder, one file at a time.

Why: the ManGO web portal fails when asked for thousands of files at once. This script talks to
the iRODS server directly, fetches files one by one and skips every file that is already
complete on disk, so an interrupted run is simply started again.

Goes in:  an iRODS collection path (shown in the ManGO portal, starts with /set/...) and a local
          destination folder outside this repository (for example ~/data/pear-thesis/synthetic).
Comes out: the same folder tree under the destination; a file counts as complete when its local
          size equals its size on the server.

Before running: log in once in a terminal (the password prompt needs a real terminal):
    uv run --with mango_auth mango_auth <student number> set set.irods.icts.kuleuven.be
Off the KU Leuven network, first open access.kuleuven.be in a browser (iRODS is firewalled).

Usage (the dependency is installed by uv for this script only; pyproject.toml is not touched):
    uv run scripts/download_mango.py /set/home/<collection> ~/data/pear-thesis/synthetic --list
    uv run scripts/download_mango.py /set/home/<collection> ~/data/pear-thesis/synthetic
"""

import argparse
import os
import time
from pathlib import Path

from irods.models import Collection
from irods.session import iRODSSession

# Written by mango_auth / iron auth; holds host, zone, user and the session token.
ENV_FILE = Path("~/.irods/irods_environment.json").expanduser()
# Attempts per file before giving up on it; the run then continues with the next file.
MAX_ATTEMPTS = 3


def resolve_collection(session, collection):
    """Turn a ManGO PID link or number into an iRODS collection path; pass a path through.

    A ManGO link such as https://mango.kuleuven.be/PID/set/<number>/c names a collection
    ("c") in zone "set" by its catalogue number. iRODS stores that number as COLL_ID, so one
    catalogue query gives the path.
    Checked 18 December 2026: link .../PID/set/187014690/c resolved to
    /set/home/MeBioS_Postharvest/Pear/Conference/synthetic_data (6,000 files).
    """
    if collection.startswith("/"):
        return collection
    number = collection.rstrip("/").removesuffix("/c").rsplit("/", 1)[-1]
    rows = list(session.query(Collection.name).filter(Collection.id == int(number)))
    if not rows:
        raise SystemExit(f"No collection with id {number} visible to this account.")
    return rows[0][Collection.name]


def list_remote_files(session, collection_path):
    """Return (remote path, relative path, size in bytes) for every file below the collection."""
    root = session.collections.get(collection_path)
    files = []
    for _collection, _subcollections, data_objects in root.walk():
        for obj in data_objects:
            relative = os.path.relpath(obj.path, collection_path)
            files.append((obj.path, relative, obj.size))
    return files


def download_one(session, remote_path, local_path):
    """Fetch one file to <name>.part, then rename, so a half-written file never looks complete."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = local_path.with_name(local_path.name + ".part")
    if part_path.exists():
        part_path.unlink()  # leftover from an interrupted run; start this file again
    session.data_objects.get(remote_path, str(part_path))
    part_path.replace(local_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "collection", help="ManGO PID link, its number, or an iRODS path /set/home/..."
    )
    parser.add_argument(
        "destination", type=Path, help="local folder (outside the repository)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="only count files and size, download nothing",
    )
    parser.add_argument(
        "--pause", type=float, default=0.0, help="seconds to wait between files"
    )
    args = parser.parse_args()
    destination = args.destination.expanduser()

    with iRODSSession(irods_env_file=str(ENV_FILE)) as session:
        collection_path = resolve_collection(session, args.collection)
        files = list_remote_files(session, collection_path)
        total_gb = sum(size for _, _, size in files) / 1e9
        print(
            f"On the server: {len(files)} files, {total_gb:.1f} GB in {collection_path}"
        )

        # Show a few names so the folder layout can be checked before downloading.
        for _remote, relative, size in files[:3]:
            print(f"  e.g. {relative} ({size / 1e6:.1f} MB)")

        # A file is complete when it exists locally with the same size as on the server.
        todo = [
            (remote, relative, size)
            for remote, relative, size in files
            if not (
                (destination / relative).exists()
                and (destination / relative).stat().st_size == size
            )
        ]
        print(
            f"Already complete locally: {len(files) - len(todo)}; to download: {len(todo)}"
        )
        if args.list:
            return

        failed = []
        for index, (remote, relative, _size) in enumerate(todo, start=1):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    download_one(session, remote, destination / relative)
                    break
                except (
                    Exception
                ) as error:  # network drop, server timeout, expired session
                    print(f"  attempt {attempt} failed for {relative}: {error}")
                    time.sleep(10 * attempt)
            else:
                failed.append(relative)
            if index % 50 == 0 or index == len(todo):
                print(f"{index}/{len(todo)} done ({len(failed)} failed)")
            time.sleep(args.pause)

    print(
        f"Finished. Failed files: {len(failed)}. Run the same command again to retry them."
    )
    for relative in failed:
        print(f"  {relative}")


if __name__ == "__main__":
    main()
