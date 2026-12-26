"""RailPredict: forecasting German train delays with an honest evaluation."""

import os

# Four threads were as fast as eight on a laptop with four physical cores. This must be set
# before scikit-learn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "4")
