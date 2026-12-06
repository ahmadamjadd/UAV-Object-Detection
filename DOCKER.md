# Running Foxtrot with Docker

With Docker, a teammate needs no Python, Node or library setup. One command builds and
starts the whole application: website, API, worker, YOLO training and MLflow uploads.

## What you need

| | |
| --- | --- |
| Docker | Docker Engine 23 or newer with Compose v2 (Linux), or Docker Desktop (Windows/macOS) |
| Computer | x86_64 (Intel/AMD). Apple M-series Macs would have to emulate it: slow and not tested |
| Disk | about 20 GB free for building; the image holds PyTorch with CUDA |
| Internet | for the first build (several GB), pretrained weights and MLflow uploads |
| GPU (optional) | an NVIDIA GPU, its driver and the NVIDIA Container Toolkit ([below](#using-an-nvidia-gpu)) |

## Start

```bash
git clone https://github.com/ahmadamjadd/UAV-Object-Detection.git
cd UAV-Object-Detection
git checkout foundation-h4-h7        # until it is merged into main
docker compose up --build
```

Open **http://127.0.0.1:8765**. The first build takes a long time; later starts take seconds.

**Already installed Foxtrot without Docker on this computer?** The first build can reuse
those downloads instead of fetching several GB again:

```bash
docker buildx build --build-context pip-cache=$HOME/.cache/pip -t foxtrot-local:0.9.0 .
docker compose up
```

| Task | Command |
| --- | --- |
| Start in the background | `docker compose up -d` |
| Watch the output | `docker compose logs -f` |
| Stop (keeps all data) | `docker compose down` |
| Update after `git pull` | `docker compose up --build` |
| Check the installation | `docker compose run --rm foxtrot foxtrot --workspace /workspace --check` |
| Use another port | `FOXTROT_PORT=9000 docker compose up` |

## First use

1. **Settings › Member**: your name (it becomes your MLflow experiment).
2. **Settings › Tracking destinations**: for DagsHub use
   `https://dagshub.com/<user>/<repo>.mlflow`, your username and token, then **Test connection**.
3. **Settings › Pretrained weights**: install `yolov8n`.
4. **Datasets**: add a dataset (next section), then **Train**.

Each member enters their own name and token. Nothing secret is built into the image.

## Getting your files in

The container cannot see your computer's files, except two folders that are shared
**read-only**:

| On your computer | Inside Foxtrot | Used for |
| --- | --- | --- |
| `docker/backgrounds/` | `/app/data/raw` (the generator's default folder) | background photos |
| `docker/import/` | `/data/import` | datasets to import |

- **Generate a dataset:** put background photos (`.jpg`/`.png`) in `docker/backgrounds/`.
  The team's own backgrounds are DVC data; if you have run `dvc pull`, use them directly:
  `FOXTROT_BACKGROUNDS=./data/raw docker compose up`.
- **Import a YOLO dataset:** copy its folder into `docker/import/`, then in **Datasets ›
  Import a folder** type `/data/import/<folder name>`.
- **From Git/DVC:** use the repository's Git URL, not a folder path on your computer.

To share other folders: `FOXTROT_BACKGROUNDS=/path/to/photos FOXTROT_IMPORT=/path/to/datasets docker compose up`

## Using an NVIDIA GPU

Without this, Foxtrot trains on the CPU. On Ubuntu, with a working driver (`nvidia-smi`
lists your GPU), install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
once:

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Then start with the GPU file as well:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

**Settings › GPU** should list your card, and **Train › Run on** selects it.
On Windows, Docker Desktop with the WSL 2 backend provides the GPU through the Windows driver.

## Where your data lives

Everything (jobs, datasets, checkpoints, weights, settings, your token) is in the Docker
volume `foxtrot_workspace`. It survives `docker compose down`, rebuilds and updates.

```bash
# Back up (the archive contains your token: keep it private)
docker run --rm -v foxtrot_workspace:/workspace:ro -v "$PWD":/backup python:3.14.4-slim \
  tar czf /backup/foxtrot-backup.tar.gz -C /workspace .

# Delete everything and start fresh (cannot be undone)
docker compose down -v
```

The Docker workspace is separate from a workspace used without Docker. Do not point both at
the same folder.

## How it was built

### Files

| File | Purpose |
| --- | --- |
| `Dockerfile` | Builds the image in two stages (plus the optional download cache above) |
| `compose.yaml` | How to run it: port, data volume, shared folders |
| `compose.gpu.yaml` | Optional addition that gives the container the GPU |
| `.dockerignore` | Sends only what the image needs; data, `.env`, secrets and Git history stay out |
| `docker/` | The two folders shared with the container (backgrounds, datasets to import) |
| `src/foxtrot/container.py` | Lets the code know it is in the container |

### The image

1. **Interface stage** (Node 22.17.0): `npm ci` and `npm run build` produce the web pages.
   Node is then thrown away.
2. **Application stage** (Python 3.14.4):
   - adds the few system libraries needed (`libgl1`, `libglib2.0-0`, `libxcb1` for OpenCV,
     `git` for DVC), downloaded over HTTPS;
   - installs `requirements.txt` with `--require-hashes`, so every teammate gets exactly the
     tested library versions. Downloads stay in Docker's build cache, outside the image, so a
     later change to the lock downloads only what changed;
   - copies `src/` and installs Foxtrot from it (the website runs the original generator, so
     the source tree has to be there);
   - runs as an ordinary user, not root.

Dependencies are installed before the code is copied, so a code change rebuilds in seconds.

One container holds the website and the worker because they cooperate through the files and
database in one workspace, and the launcher already starts and stops them together.

### Settings in `compose.yaml` that matter

| Setting | Why |
| --- | --- |
| `127.0.0.1:8765:8765` | Only your own computer can open the app. It has no login, so never publish it to the network |
| `workspace` volume | Data survives rebuilding or removing the container |
| `init: true` | Forwards stop signals and cleans up finished child processes |
| `stop_grace_period: 60s` | Gives a running training time to stop cleanly |
| `shm_size: 2gb` | PyTorch data loading fails with Docker's 64 MB default |
| `platform: linux/amd64` | The locked libraries are x86_64 builds |

### Changes to the application

A normal installation behaves as before, except for the third point, which fixes both.

1. **Listening address.** Foxtrot listens on 127.0.0.1 only. Docker cannot forward to that
   inside a container, so there (and only there) it listens on the container's network.
   Requests must still be addressed to 127.0.0.1 or localhost and carry the session token.
   "In the container" needs both the image's `FOXTROT_IN_CONTAINER=1` and Docker's marker file.
2. **Crash recovery.** Foxtrot records which process runs a job. A killed container's
   successor cannot see those processes and would block new jobs as "ownership uncertain".
   In the container, a process from an earlier container is known to be gone, so the job is
   marked *interrupted* and can be resumed.
3. **Clean stop.** The stop signal used by `docker stop` (SIGTERM) ended the launcher before
   it stopped the worker. It now shuts down the same way as Ctrl+C.
4. **GPU message.** Without GPU access, the app says the container was started without it.

Tests: `tests/test_container.py` and the SIGTERM test in `tests/test_api_launcher.py`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `permission denied ... docker.sock` | `sudo usermod -aG docker $USER`, then log out and in |
| `port is already allocated` | Stop a Foxtrot running without Docker, or set `FOXTROT_PORT` |
| `could not select device driver "nvidia"` | The NVIDIA Container Toolkit is missing (see above) |
| Generator says no backgrounds | Put photos in `docker/backgrounds/` (or set `FOXTROT_BACKGROUNDS`) |
| Import says the folder does not exist | Use the `/data/import/...` path, not your computer's path |
| `no space left on device` while building | Free disk space; `docker system prune` removes unused images |
| `Hash Sum mismatch`, `bad record mac` or `SSL` errors while building | Downloads were damaged on the way (a busy mirror or an unstable connection); run the build again later. What finished is kept |
