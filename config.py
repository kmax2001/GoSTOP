import os

from omegaconf import OmegaConf

CODE_ROOT = os.path.dirname(os.path.abspath(__file__))

# Configs reference repo-relative paths as ${code_root:}/... so they keep
# working after hydra chdirs into the run directory.
if not OmegaConf.has_resolver("code_root"):
    OmegaConf.register_new_resolver("code_root", lambda: CODE_ROOT)
