# Root filesystem deployment for embedding

The shared deployment driver lives in the Crawl4AI fork under
`integrations/mcp/deploy/rootfs/service.py`.
On arm the wrapper uses its normal /data checkout while preparing releases.
Set `ARM_ROOTFS_DRIVER` to use a different path to the checked-out driver.
Running services use files from the selected release on the root filesystem.

Before staging, populate the source asset cache with the four serving models, the EmbeddingGemma 2 projector, and the generated embedding-worker release as described in the [service guide](../../service/README.md). The stage verifies the model and worker hashes, checks that the patches agree with the selected revision and rejects symlinks to other filesystems. The release includes the rendered systemd unit and Caddy site file. The service retains its systemd state directory.

```sh
python3 service/build_worker.py --revision HEAD
./deploy/rootfs/rollout stage --revision HEAD
```

The stage command archives the selected Git commit, builds any runtime
dependencies in a fresh, private root-filesystem release, and prints its path.
Use the same `--revision REF` for the build and stage to select another commit.
The builder checks the local Python sources, patch set and asset lock against
that revision. The stage requires a clean worker from that commit. Assign the
reported absolute directory to `release`. The stage reads the commit, so local source
changes must be in that revision. Check that the serving user has lingering
enabled and that the unit is enabled to start on boot.

```sh
loginctl show-user "$USER" -p Linger
systemctl --user is-enabled embedding-mcp.service caddy.service tunnel-client@embedding-mcp.service
./deploy/rootfs/check-detached "$release/app"
```

The detached check requires Linux, sudo, and an installed Caddy site. It
unmounts `/data` inside a private mount namespace and brings up loopback
inside a private network namespace. As the serving user it validates the full
Caddyfile, runs just the embedding routes over isolated HTTP, and starts the
candidate twice with temporary SQLite state. It exercises discovery, token
layouts, real vectors from all four models and worker shutdown. It uses the configured web root, so repeat it
after switching static files. It does not restart the host or test external TLS.

On this host, `~/caddy/Caddyfile` imports
`~/.config/embedding-mcp/caddy-import.caddy`. That file imports the absolute
path of `site.caddy` in the same directory with the host's approved IP ranges.
For a first installation use the rendered `$release/embedding-mcp.service` and
`$release/embedding-mcp.caddy` as the user unit and site file. Keep the host
allowlist separate. The tunnel profile connects directly to loopback port 18765.
Do not start a second tunnel client.

For an update, check `runtime_status` for queued or active work before switching.
An engine change invalidates unfinished jobs. The driver installs a versioned
systemd drop-in, restarts the service and probes `/healthz`. To switch the web
root too, supply the exact old value. Omit the Caddy arguments for a backend
update only. A change to routing requires a separate review of the rendered
site file as the driver only substitutes the web root.

```sh
config="$HOME/.config/embedding-mcp/site.caddy"
old_web=$(awk '$1 == "root" && $2 == "*" {print $3}' "$config")
./deploy/rootfs/rollout activate "$release" --caddy-file "$config" --old-web "$old_web"
curl --fail http://127.0.0.1:18765/healthz
./deploy/rootfs/check-detached "$release/app"
```

The driver validates the shared Caddy configuration before reloading it.
Verify the live HTTPS landing page, model list and MCP tool calls separately.
Use `/health` only on the private llama.cpp worker socket.

### Release retention

`service.json` sets `max_retained_releases` to `2` (keep the new release and the
immediate previous release resolved from the pre-switch unit drop-in) and lists
`retention_reference_files` (`~/caddy/Caddyfile`,
`~/.config/embedding-mcp/caddy-import.caddy`, and
`~/.config/embedding-mcp/site.caddy`).

- Automatic pruning is **disabled by default** and requires
  `ROOTFS_ENABLE_AUTOMATIC_PRUNING=1` as an explicit opt-in after establishing
  an exclusive-writer/quiescence guarantee and stable mount topology. The
  helper's parent inode lock alone cannot exclude concurrent non-cooperating
  same-UID edits or privileged mount-table changes.
- Only complete releases with a valid `activation-success.json` and no
  `activation-failed.json` are eligible. Staged/incomplete releases, unmarked
  legacy releases, unresolved rollback targets, mountpoints, unsafe hard-link
  trees, and releases referenced by Caddy (including imports), systemd units,
  `EnvironmentFile`, or same-UID `/proc` entries are preserved.
- Checks fail closed when reference files, imports, specifiers, mounts, or
  `/proc` entries cannot be read or modeled cleanly (on this host, unreadable
  same-UID `/proc` entries currently cause pruning to skip). A backend-only
  activation leaves Caddy on an older web root, so that release stays until
  the Caddy site is updated.
- The rootfs base must remain on the host root mount (separate bind/submounts
  are rejected).

The release's private `rollback/` directory maps saved configurations to their
previous paths. For a manual rollback restore those files, remove a newly
created release drop-in if it had no prior copy, run `systemctl --user daemon-reload`,
and restart the affected service. Reload Caddy when its configuration changes.
Verify the loopback health and tool listing again. Keep the persistent state
directory when switching between releases.
