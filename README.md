## About

skvaider is a proxy and router for (Open)AI-APIs.

Features:

* route requests to different backend servers based on model availability and load
* automated health checks
* automated model discovery
* token authentication

> The name `skvaider` is derived from the Swedish word `skvader` which is one
> of those mythical beasts concocted from multiple real animals. Incidentally
> a flying rabbit seems more than apt as this project was started by the
> Flying Circus.

## Development environment

> This requires a local Nix installation.
> This also requires a devenv installation.

This will start the development server, postgresql, and other auxiliary services.

```bash
$ devenv up
```

### Variations of the development environment

You can also activate the development environment with devenv shell:

```bash
$ devenv shell
```

## Testing

```bash
$ devenv shell
$ run-tests
```


## Authentication

skvaider authenticates API clients via bearer tokens. Add one or more tokens to
your `config.toml`:

```toml
[auth]
admin_tokens = ["<token>"]
```

Generate a secure token:

```bash
openssl rand -hex 32
```

The same token is used by `check-skvaider` (read from
`config.auth.admin_tokens[0]`), by `skvaider-ctl`, and by API clients in the
`Authorization: Bearer <token>` header.

## Backend placement and maintenance

Backend placement follows Ceph's OSD flags: `up`/`down` is reachability and
`in`/`out` is placement intent. Both are explicit flags; they are not derived
from each other or from maintenance.

`skvaider-ctl` changes them on a running proxy:

```bash
export SKVAIDER_PROXY_URL=https://skvaider.example.net
export SKVAIDER_ADMIN_TOKEN=<admin token>

skvaider-ctl status
skvaider-ctl out http://backend-1:8000
skvaider-ctl in  http://backend-1:8000
skvaider-ctl down http://backend-1:8000
skvaider-ctl up   http://backend-1:8000
skvaider-ctl maintenance enter http://backend-1:8000 --wait 300 --reason reboot
skvaider-ctl maintenance exit  http://backend-1:8000
```

Entering maintenance sets the maintenance flag. The proxy immediately stops
placing new models there, redistributes the map, and only marks the backend
`out` once every model it still runs has a loaded replacement elsewhere (or
is no longer configured). The models themselves keep running on the backend,
so exiting maintenance can put it back into service without reloading.
`enter` waits until the backend is `out`; exiting restores the previous `in`
state unless an operator explicitly changed it during maintenance.
Maintenance is independent of the `up`/`in` flags and only changes them.

On the machine itself, `skvaider-maintenance enter --url <inference URL>` is
the handshake used by the fc-agent maintenance hooks: it sets the maintenance
flag and waits until the proxy reports the backend as `out`. `exit` withdraws
it again. Both commands can also be run by hand.


## Embedding reference files

Pre-recorded embedding vectors used for numerical stability checks. Format:
`{model_id: {text: [float, ...]}}`. Consumed by the inference health check
Consumed by the inference health check (`embedding_verification_file` in inference config).

Generate from a live instance:

```bash
skvaider-generate-embedding-reference \
    --config config.toml \
    --url https://ai.example.com \
    --dataset dataset.txt \
    --output embeddings-reference.json
```

`dataset.txt` is one sentence per line. The tool reads `task = "embedding"` models from the
proxy config — re-run after any weight update.

In fc-nixos the default reference is `nixos/roles/embeddings-reference.json` (`lib.mkDefault`).
Regenerate it and commit when weights change; override per-server in local NixOS config if needed.
