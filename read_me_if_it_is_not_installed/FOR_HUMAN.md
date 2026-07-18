# Installing unslothbench — for humans

### Requirements

- Docker Engine ≥ 20.10
- Docker Compose v2 (`docker compose` — comes with modern Docker)
- ~200 MB free disk for the image; the SQLite DB stays under a few MB
- (optional) a HuggingFace token — recommended to avoid rate-limiting the
  daily crawl of ~1400 models. Create one at
  <https://huggingface.co/settings/tokens> (read scope is enough).

### One-line install

```sh
curl -fsSL https://raw.githubusercontent.com/RepnikovPavel/unslothbench/main/read_me_if_it_is_not_installed/install.sh | sh
```

This clones the repo, builds the Docker image, and starts the container. It
reads two optional environment variables:

- `HF_TOKEN` — passed through to the container (recommended).
- `HOST_PORT` — host port to expose (default `48231`).

### Manual install

```sh
git clone https://github.com/RepnikovPavel/unslothbench.git
cd unslothbench
cp .env.example .env
# edit .env and put your HF_TOKEN there
docker compose up -d --build
```

### Verify

```sh
curl -fsS http://localhost:48231/catalog -o /dev/null && echo OK
```

Then open <http://localhost:48231/catalog> in a browser.

### Uninstall

```sh
docker compose down -v       # from the unslothbench directory
rm -rf ~/unslothbench        # if cloned by install.sh, this is the default path
```
