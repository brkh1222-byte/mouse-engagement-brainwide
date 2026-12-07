"""Project-wide settings: paths, data-access settings and analysis constants.

Everything that more than one script needs lives here, so a number is changed in
one place only. Analysis constants that are part of the pre-registration are
marked PREREG; once `preregistration/prereg.md` is committed, changing one of them
is a deviation that must be logged as a dated amendment.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                      # git-ignored cache
IBL_DIR = DATA / "ibl"
IBL_TRIALS_DIR = IBL_DIR / "trials"       # one parquet per session
IBL_FEATURES_DIR = IBL_DIR / "features"   # cached pre-stimulus spike counts + covariates
ONE_CACHE = DATA / "one_cache"            # ONE's own download cache
STEINMETZ_DIR = DATA / "steinmetz"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

for _d in (IBL_TRIALS_DIR, IBL_FEATURES_DIR, ONE_CACHE, STEINMETZ_DIR, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- IBL access
# Public read-only credentials published by IBL. ONE warns (Dec 2026) that this
# shared account "will be retired soon": if login fails, register a personal
# account at https://openalyx.internationalbrainlab.org/signup and put the
# username/password in environment variables ONE_USER / ONE_PASS instead.
ONE_BASE_URL = "https://openalyx.internationalbrainlab.org"
ONE_PUBLIC_USER = "intbrainlab"
ONE_PUBLIC_PASS = "international"
BWM_TAG = "Brainwidemap"                  # 459 sessions / 699 insertions / 139 mice (checked 2026-12-05)

# ---------------------------------------------------------------- GLM-HMM (behaviour)
N_STATES = 3                              # PREREG (Ashwood et al. 2022)
GLMHMM_PRIOR_SIGMA = 2.0                  # std of Gaussian prior on GLM weights (MAP fits)
GLMHMM_DIRICHLET_ALPHA = 2.0              # Dirichlet prior on transition rows (MAP fits)
GLMHMM_N_INITS = 5                        # random restarts of the global fit
STATE_POSTERIOR_THRESHOLD = 0.8           # PREREG: a trial gets a state label only if posterior > 0.8
RANDOM_SEED = 20261205

# ---------------------------------------------------------------- neural features
PRESTIM_WINDOW = (-0.4, -0.1)             # PREREG: seconds relative to stimOn_times
MIN_UNITS_PER_REGION = 5                  # PREREG: region x session needs >= this many good units
ATLAS_MAPPING = "Beryl"

# ---------------------------------------------------------------- session inclusion
MIN_TRIALS_PER_STATE = 20                 # PREREG: >= 20 engaged AND >= 20 disengaged labelled trials
