"""Session-local administrator authorization; no credentials in source."""
import contextvars
import hmac
import time
from contextlib import contextmanager

_analysis_write = contextvars.ContextVar('afm_analysis_write', default=False)

def is_admin():
    import streamlit as st
    return bool(st.session_state.get('_afm_admin_until', 0) > time.monotonic())

def require_admin():
    if not is_admin():
        raise PermissionError('Administrator access required. Unlock Admin Mode in the sidebar.')

def write_allowed():
    return _analysis_write.get() or is_admin()

@contextmanager
def analysis_write():
    token = _analysis_write.set(True)
    try:
        yield
    finally:
        _analysis_write.reset(token)

def admin_panel():
    import streamlit as st
    with st.sidebar.expander('Administrator access', expanded=False):
        if is_admin():
            st.success('Admin Mode — unlocked')
            if st.button('Lock Admin Mode', key='afm_admin_lock'):
                st.session_state.pop('_afm_admin_until', None)
                st.rerun()
        else:
            st.caption('Researcher Mode — analysis and new results only')
            try:
                secret = str(st.secrets.get('AFM_ADMIN_KEY', ''))
            except Exception:
                secret = ''
            if not secret:
                st.info('Administrator key not configured in Streamlit Secrets.')
                return
            with st.form('afm_admin_form', clear_on_submit=True):
                key = st.text_input('Private key', type='password')
                submit = st.form_submit_button('Unlock Admin Mode')
            if submit:
                now = time.monotonic()
                if now < st.session_state.get('_afm_admin_retry', 0):
                    st.error('Wait before trying again.')
                elif hmac.compare_digest(key.encode(), secret.encode()):
                    st.session_state['_afm_admin_until'] = now + 1800
                    st.rerun()
                else:
                    st.session_state['_afm_admin_retry'] = now + 5
                    st.error('Incorrect key.')
