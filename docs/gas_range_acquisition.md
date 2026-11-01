# Prepared UCI251 range acquisition

Status: **not authorized and not launched**. This is a transport plan needed to
obtain the complete source for the frozen scientific pilot, not evidence of task
quality, native schema, or a publication contribution. Offline evidence is in
`outputs/p1r_spatial/gas_bounded_range_preflight_v1/` and the single experiment
index. The two earlier owner-authorized attempts are terminal; the reply allowing
one bounded recovery did not authorize another operation.

The stored replies lack ETag, Last-Modified, Content-Length and Content-Range.
Neither old partial will be resumed, overwritten, deleted or spliced. The source
URL remains the exact existing UCI251 URL; there is no new endpoint, HEAD,
redirect, whole-body fallback or automatic cache cleanup.

## Proposed operation

| Limit | Bound | Enforcement |
| --- | --- | --- |
| Requests | At most 257 GETs | One probe plus contiguous ranges; reserve before opening |
| Application-returned body | At most 8 GiB | Count all returned bytes, including partial errors and a surplus byte |
| Object | At most 8 GiB minus one byte | Leave one global failure-byte reserve |
| Whole wall time | At most two hours under the specified Linux launcher | SIGALRM plus external TERM/KILL supervision |
| Socket wait | 120 seconds idle timeout | This is not a per-read wall guarantee |
| Disk preflight | At least 9 GiB free | Refuse without deleting data or caches |
| Concurrency | One transfer, one numeric thread | Existing nice19/idleIO/1GiB resource preflight |

First request `Range: bytes=0-0`, retaining the byte only after a valid response.
Require status206, exact source URL, a finite matching Content-Range and a strong
quoted ETag. Continue at offset1 in ranges of at most32MiB, sending the same ETag
in If-Range. Refuse changed range/total/tag, ambiguous headers, nonidentity content
encoding or multipart bodies before reading them. Permit validated length,
chunked or connection-close framing. A short body, surplus byte or request/read
failure ends the operation; no failed range is retried.

This deliberately does not infer range support from old headers. If the provider
does not supply the required range and validator behavior, the operation stops
after the probe response metadata without reading its body. Actual capability
and native transport remain unqualified until an authorized observation.

[RFC9110 sections13.1.5 and14](https://www.rfc-editor.org/rfc/rfc9110.html#section-13.1.5)
define conditional ranges and validator comparison. Our exact-header and budget
checks are a restricted acquisition policy, not a general HTTP conformance claim.
Application byte counts exclude headers, TLS and socket prefetch; they are not
physical network-traffic measurements.

## Identity, failure and crash handling

New authorization must bind one operation ID to these exact paths:

- Body: `/data/datasets/autorole_uci251_identity_ranges_v1/archive.transport.part`
- Evidence directory: `/home/dodo/projects/AutoRole/outputs/p1r_spatial/gas_identity_range_acquisition_v1`

The body parent must exist with private permissions. The evidence directory and
body must be new. Directory-entry syncs precede the first request. Each immutable
request reservation and its checkpoint are synced, atomically renamed and their
directory synced before opening the request. Successful segments sync their body
before committing their receipt. Checkpoints distinguish the synced prefix from
an uncertain retained suffix. A crash gap or interrupted operation cannot restart
automatically or reuse the authorization at a different path.

These are software ordering and fault-injection checks. They do not establish
real network behavior or persistence under an actual power failure. Complete
transport means only contiguous returned bytes with retained length/SHA256; a
separate bounded catalogue-only check is still required. No member or sealed
confirmation values are decoded by this client.

## Prepared launch after new owner authorization

`authorization_template_v2.json` in the offline evidence directory is deliberately
nonlaunchable. Only a fresh explicit owner reply can populate its source and
quoted reply. It includes the exact path, operation and budget bindings.

The empty private body parent is prepared in `prepared_parent.json`: both the
directory and its parent were synced after creation. Verify it is still private
and empty; never recreate or remove an existing operation directory. Verify the
implementation/config hashes recorded in `prepared_proposal_v2.json`. Keep all
750 preflight artifacts immutable. The current launch command is recorded in
`outputs/p1r_spatial/gas_launch_readiness_state_compaction_v1/prepared_launch_overlay.json`;
it changes only the authorization pathname. The earlier document/argv remain
recoverable from the750 snapshot and Git commit7aed7f26.

Store the eventual owner receipt in the new
`outputs/p1r_spatial/gas_identity_range_launch_v1/` directory, separate from the
closed preflight, empty body parent and future transfer evidence directory. This
receipt directory is created only when recording an actual reply. Do not add the
receipt to the closed750 directory or pre-create the transfer evidence directory.
After authorization and hash/preflight checks, run from the repository root:

```bash
timeout --signal=TERM --kill-after=5s 7195s env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/data/acquire_gas_ranges.py \
  --authorization outputs/p1r_spatial/gas_identity_range_launch_v1/owner_authorization.json \
  --destination /data/datasets/autorole_uci251_identity_ranges_v1/archive.transport.part \
  --evidence-dir outputs/p1r_spatial/gas_identity_range_acquisition_v1
```

The external supervisor can terminate before the internal7200s alarm; durable
reservations then remain incomplete evidence. A terminal transfer does not
authorize a retry. No actual provider request has been made in this preflight.
