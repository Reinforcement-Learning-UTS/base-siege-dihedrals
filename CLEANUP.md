# Completed-coursework archive cleanup

30 November 2026.

The active repository retains all 51 final inference checkpoints (212,250,251 unique bytes), their 114 tracked aliases, original training manifests, contracts, source-compatibility records, app code, demonstration replays and final result evidence. The demo's 196 deployment inputs retain their original Git blob identities.

2,826 intermediate LFS paths referring to 2,781 non-catalog payloads have been removed from the published Git history. These account for 10,401,291,499 unique payload bytes. They include training recovery state, intermediate checkpoints, progress databases, long run histories and research archives. Final checkpoints inside the run directories are retained.

The original Git history and complete LFS payload collection are retained in a verified operator-held offline recovery archive. Historical research runbooks describe that complete archive; exact training recovery or experiments needing removed files require restoring the archived payloads. The public demo continues to use the final-model catalog and models/lfs-paths.txt.

Remote LFS storage is a separate lifecycle from Git history. A server-side purge of obsolete payloads is required before the associated GitHub LFS storage is reclaimed. The current repository identity is preserved.
