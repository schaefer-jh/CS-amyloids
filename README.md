# CS-amyloids
Tools for cryo-SPARC RELION connected helical reconstruction. Mostly vibe-coded with Claude.

## CS-workflow_amyloid-processing.json
Contains an import-ready .json workflow for cryo-SPARC (generated in v.4.7.0), which can be used following the developers instructions (https://guide.cryosparc.com/application-guide-v4.0+/workflows).

## cs2relion_helical.py
Standalone CryoSPARC 4.x filament/helical particles → RELION 5 helical STAR file.
Requires ONLY: numpy, pandas  (no pyem, no IMOD, no special environment)

## relion_watchdog.py
relion_watchdog.py  —  Live monitor for RELION helical refinement 
Connects via SSH, reads run.out + model.star, plots convergence in real time.
Class maps are rendered on the server (no X11 needed) and downloaded as PNGs.
