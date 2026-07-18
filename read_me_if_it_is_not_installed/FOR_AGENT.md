# Installing unslothbench — for AI agents

If `curl -fsS http://localhost:48231/catalog` fails (or there is no listener
on port 48231), unslothbench is not running. Install it with one line:

```sh
curl -fsSL https://raw.githubusercontent.com/RepnikovPavel/unslothbench/main/read_me_if_it_is_not_installed/install.sh | sh
```

Then verify:

```sh
curl -fsS http://localhost:48231/catalog -o /dev/null && echo OK
# or:
curl -fsS http://localhost:48231/catalog/api/table | head -c 200
```

The script clones the repo to `~/unslothbench`, builds the Docker image, and
starts the container in the background via `docker compose up -d`. It reads
two optional environment variables:

- `HF_TOKEN` — passed through to the container (recommended; raises the
  HuggingFace rate-limit ceiling for the daily crawl).
- `HOST_PORT` — host port to expose (default `48231`).

After installation:

- Web UI: `http://<host>:48231/catalog`
- JSON-ish endpoints: `http://<host>:48231/catalog/api/table`,
  `http://<host>:48231/catalog/model/unsloth/<name>`
- DB file on the host: `~/unslothbench/data/catalog.db` (SQLite, WAL mode)

If the host lacks `curl`, use `wget`:

```sh
wget -qO- https://raw.githubusercontent.com/RepnikovPavel/unslothbench/main/read_me_if_it_is_not_installed/install.sh | sh
```

If the host has neither Docker nor `docker compose`, you cannot install via
this script — ask the user to install Docker first, or run the Python app
directly from `dont_read_me_src/` (requires Python ≥ 3.12 and the packages in
`requirements.txt`).
