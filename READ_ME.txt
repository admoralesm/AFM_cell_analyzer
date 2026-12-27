AFM frame check for v16

Website
Replace only afm_ui.py on your existing v16 GitHub branch. Reboot Streamlit.
The analysis engine stays at relay 16. Open a saved full-resolution result
or choose Load full-resolution results and save options. Review the coverage
line and Check jumps in the shortening graph. A continuous sequence confirms
frame IDs in the result. It cannot verify that tracking was correct.
The compressed overview is collapsed by default. No smoothing is applied.

Mac (optional)
This is the same installer with a live log command. Run it once from the
extracted folder by typing bash followed by a space in Terminal, dragging
Install_AFM.command into the window and pressing Return. Open a new Terminal
and type afm live. Use afm start only if the Mac worker is stopped. Control-C
exits the log viewer. This installer uses the existing launcher, stores the
controller under ~/.afm-shortcuts and adds an afm function to ~/.zshrc if
missing. The original shortcut can also show the log without reinstalling.
tail -F ~/.afm-shortcuts/worker.log

During active processing local log updates normally follow the remote status
update interval of about 20 seconds. OneDrive delays can pause these messages.
