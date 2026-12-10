# Source attribution

Optional leader teleoperation, backend NEXT recording and H5 export were ported
from `gong208/hexfellow_FACTR2` commit
`fa20a88970b5867dfec8693fb34c7e321df7e22f`. The integration retains this
checkout's spawn-based macOS runtime and physics-clock NEXT recorder. Original
leader-tool authorship, mechanical-design links and resource notices are preserved.

This macOS adaptation starts from `ZiWang1105/hexfellow-deploy-106` commit
`9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9`. Its changes cover portable builds,
spawn-based process startup, macOS IPC/rendering, tests and setup documentation.
Existing source comments, resource notices and controller contracts are retained.

The deployment owns its runtime and robotics implementations. They are edited,
built, tested, and versioned in this repository. Neither former package is
imported, installed, cloned, or resolved at runtime.

The initial robotics implementation was extracted from Wzz-D/UMI_Hardware at
`e4dbcc9983516e20d59363680c60066a8571c0e6`. No repository-wide license was found
at that revision; this extraction does not invent a license grant. Original
author comments and resource-specific notices remain.

The process/topic implementation derives from HaoruXue/deploy-anything at
`6c2bda40ebee56ab3a50b8dd62aaf4df5814e5a8`, under Apache-2.0. The complete
license is retained in `licenses/runtime-APACHE-2.0.txt`. This extraction changes
package ownership, import paths, build integration, resource resolution, and
source binding. It preserves the existing controller and communication behavior.

`docs/OWNED_RUNTIME_PROVENANCE.json` records exact source hashes and destination
paths. These historical names identify attribution, not live dependencies.
