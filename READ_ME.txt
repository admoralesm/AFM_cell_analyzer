AFM Cell Analyzer v16.2 | Shortening graph update

Replace only afm_ui.py on the GitHub branch used by Streamlit, then reboot
Streamlit. Keep the existing v16 worker and all other files.

Load a full-resolution v16 result under Cell Tracking. When the run detected
groups with little image change, Smooth display of similar frames is enabled.
Each blue dot is the median of a group at its midpoint. The connecting line
is a shape-preserving interpolation for visual review. It cannot recover
motion between observations. Brief peaks may look smaller, and their apparent
timing can shift. Orange lines span missing intervals only if enabled.

Use Show measured points for a raw overlay, or turn off the smooth display
for the original frame-by-frame trace. Use the original trace to check timing
and amplitudes. No change to detection, exports or saved cell measurements.
If no groups were detected or the saved result lacks the v16 group flags,
the graph stays in raw mode. The compressed overview is unchanged.
