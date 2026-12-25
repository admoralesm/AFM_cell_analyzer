"""
AFM Cell Analyzer v6

Force-curve analysis for single-cell compression using the Lulevich two-term
model. Settings live in one place, the fit is live, and every result comes
with the diagnostics needed to tell a real measurement from a bad window.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import fnmatch
import html
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime

# Limit native numerical worker pools on shared cloud servers.
# Set before importing scientific libraries; does not change analysis models.
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_thread_env] = "1"

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from analysis_timing import TimedProgress, timed_spinner, duration as _duration
