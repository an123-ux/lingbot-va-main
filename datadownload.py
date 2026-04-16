export HF_ENDPOINT=https://hf-mirror.com
python -u - <<'PY'
import os
import time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

REPO = "robbyant/robotwin-clean-and-aug-lerobot"
REPO_TYPE = "dataset"
SUBDIR = "lerobot_robotwin_eef_aug_500/adjust_bottle-aloha-agilex_randomized_500-1000"
LOCAL_DIR = "/shengqiran/axx/lingbot-va-main/data"
ENDPOINT = "https://hf-mirror.com"

MAX_RETRY = 3
RETRY_WAIT_SEC = 6

api = HfApi(endpoint=ENDPOINT)
local_root = Path(LOCAL_DIR)
fail_log = local_root / "download_failures.log"
local_root.mkdir(parents=True, exist_ok=True)

listed = 0
queued = 0
skipped = 0
ok = 0
fail = 0

print("[1/2] start listing + downloading...", flush=True)

for obj in api.list_repo_tree(
    repo_id=REPO,
    repo_type=REPO_TYPE,
    path_in_repo=SUBDIR,
    recursive=True,
):
    listed += 1

    if listed % 50 == 0:
        print(f"[LIST] entries={listed} queued={queued} ok={ok} skip={skipped} fail={fail}", flush=True)

    if not isinstance(obj, RepoFile):
        continue

    queued += 1
    remote_path = obj.path
    local_path = local_root / remote_path

    if local_path.exists():
        skipped += 1
        if queued % 20 == 0:
            print(f"[SKIP] {queued} {remote_path}", flush=True)
        continue

    success = False
    for attempt in range(1, MAX_RETRY + 1):
        try:
            print(f"[DL] {queued} try={attempt} {remote_path}", flush=True)
            hf_hub_download(
                repo_id=REPO,
                repo_type=REPO_TYPE,
                filename=remote_path,
                endpoint=ENDPOINT,
                local_dir=LOCAL_DIR,
                local_dir_use_symlinks=False,
                etag_timeout=30,
                resume_download=True,
            )
            ok += 1
            success = True
            break
        except Exception as e:
            print(f"[ERR] try={attempt} {remote_path} -> {e}", flush=True)
            if attempt < MAX_RETRY:
                time.sleep(RETRY_WAIT_SEC)

    if not success:
        fail += 1
        with open(fail_log, "a", encoding="utf-8") as f:
            f.write(remote_path + "\n")

print("[2/2] done", flush=True)
print(f"listed={listed} files={queued} ok={ok} skip={skipped} fail={fail}", flush=True)
print(f"failed list: {fail_log}", flush=True)
PY