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

- Automatic pruning is **disabled by default and hard-blocked** by the current
  shared helper (`AUTOMATIC_PRUNING_BOUNDARY_ENFORCED = False`); setting
  `ROOTFS_ENABLE_AUTOMATIC_PRUNING=1` cannot bypass the guard; both activation
  and the destructive `prune_releases()` entry point enforce it. The helper's lock
  cannot exclude non-cooperating same-UID edits or privileged mount changes.
  Do not remove the guard until a root-managed coordinator enforces exclusive
  writers and mount stability. If `ARM_ROOTFS_DRIVER` overrides the default
  shared helper, verify that alternate driver enforces the same boundary.
- Only complete releases with a valid `activation-success.json` and no
  `activation-failed.json` are eligible. Staged/incomplete releases, unmarked
  legacy releases, unresolved rollback targets, mountpoints, unsafe hard-link
  trees, and releases referenced by Caddy (including imports, file matchers,
  relative `try_files`, and `php_fastcgi` root usage), systemd units (including
  generated user roots), user-manager path-bearing environment values,
  `EnvironmentFile`, or visible `/proc` processes are preserved. Every
  `file_server` handler returns unknown because implicit/inherited roots and
  Caddy process CWD are not modeled; nested `browse` template operands are not
  independently resolved. Nonempty system-unit `PassEnvironment`, or nonempty manager
  `DefaultEnvironment` make the scan unknown. Bare `Exec*` names require a
  resolved `ExecSearchPath`; possible PATH overrides from `Environment`,
  `EnvironmentFile`, or `PassEnvironment` make the scan unknown. Because the
  scanner does not merge unit/drop-in settings, a bare `Exec*` in one scanned
  file plus `ExecSearchPath`, `Environment=PATH`, a nonempty `EnvironmentFile`,
  or nonempty `PassEnvironment` in another file for the same manager makes the
  manager scan unknown; `Exec*` in an unclassified unit root is also unknown.
  Any unclassified-root PATH source combined with a classified system/user bare
  executable also makes the scan unknown. Unit roots come from each running
  manager's `org.freedesktop.systemd1.Manager.UnitPath` D-Bus property, queried
  separately; helper-side `systemd-analyze unit-paths` is not a substitute. The
  scan also returns unknown when helper/account `HOME` or the user manager's XDG
  search environment disagree, unit-path overrides are present, user/system roots
  overlap, or a root's path suggests the wrong manager.
  Optional `EnvironmentFile` globs are expanded and each matched file's
  assignments are inspected; the original glob's symlink hops are checked even
  when it has no matches. Unreadable or ambiguous expansions make the scan
  unknown. Absolute process/user-manager environment values are inspected through
  symlinks, including globs even when their variable name is not recognized as
  path-like. Unclassified relative values, including quoted/escaped basenames, are
  resolved against the live process cwd or a modeled unit `WorkingDirectory` and
  checked through symlinks; unknown cwd fails closed. Any nonempty relative
  user-manager environment value fails closed because units can have different
  working directories. Colon-bearing environment values are
  checked as whole absolute paths and as list components; empty or relative components,
  including all-relative values, make the scan unknown when semantics are
  ambiguous. `EnvironmentFile` values use a conservative single-line systemd
  parser that preserves repeated interior whitespace and quotes outside an
  opening quote; unsupported multiline values, quote concatenation, or ambiguous
  quoting make the scan unknown; `EnvironmentFile` contents are literal, so unit
  specifiers such as `%h` are not expanded and unresolved percent-bearing values
  fail closed.
  `LD_PRELOAD` space/colon lists and `LD_AUDIT` colon lists are parsed per
  variable in process environments, systemd `Environment=`/`EnvironmentFile=`,
  and the user manager environment; relative or empty entries, including
  all-relative lists, make the
  scan unknown. Unresolved relative or ambiguous globs, including under
  unrecognized variable names, also make the scan unknown.
  Process shell/runtime detection uses both `/proc/PID/exe` and argv to resist
  spoofed `argv[0]`; the current Python helper/coordinator is not rejected solely
  for its interpreter, but its argv, environment, cwd/root, maps, and mountinfo
  are still scanned. Relative argv operands after `--` and attached values such as
  `--input=-weights` are checked even when they begin with `-`. A proc-only
  ` (deleted)` marker is removed only for proc-derived paths, and both literal
  and marker-stripped interpretations are inspected; argv/environment values are
  preserved exactly. Only the exact current releases/quarantine directory FDs,
  verified by inode, are excluded; every other FD remains a reference check.
  `/proc/PID/maps` pathnames are parsed from bytes with whitespace preserved;
  octal-escaped forms return unknown because they can be ambiguous with literal
  backslash sequences.
  Compiler include `-I`, library search `-L`, and output-path `-o` options are
  checked in separate and attached forms. `OUTPUT` remains path-bearing when its
  attached value starts with `-`; resolve it from process cwd/WorkingDirectory or
  fail closed. Systemd `Exec*` attached values such as `--input=-weights` are
  resolved against `WorkingDirectory`; unmodeled dash-prefixed option values fail
  closed. A unit `Exec*` and `WorkingDirectory` setting split across related
  base/drop-in fragments returns unknown, including template/instance,
  dash-prefix, type-wide, and unclassified-root drop-ins. Empty
  `WorkingDirectory=` resolves to `/` for the system manager and the manager
  home for the user manager.
- Checks fail closed when reference files, imports, specifiers, mounts, or
  `/proc` entries cannot be read or modeled cleanly (hidden PIDs or unreadable
  metadata for any visible process make pruning skip). Per-process mountinfo
  preserves a candidate with a nested mountpoint even when that mount uses a
  different device. A backend-only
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
