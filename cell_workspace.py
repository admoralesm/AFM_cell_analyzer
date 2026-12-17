"""Cell library component and independent Plotly windows; no scientific processing."""
import json
from pathlib import Path
import streamlit.components.v1 as components
from plotly.offline import get_plotlyjs

_grid = components.declare_component('afm_cell_grid', path=str(Path(__file__).parent / 'cell_grid'))

def browse_grid(frame, key, admin=False):
    return _grid(rows=json.loads(frame.to_json(orient='records')), columns=list(frame.columns), admin=admin, key=key, default=None)

def floating_plots(cell, figures):
    def safe(value):
        return json.dumps(value, ensure_ascii=True).replace('<', '\\u003c')
    payload = [{'id': i, 'title': title, 'figure': json.loads(fig.to_json())} for i,title,fig in figures]
    template = (Path(__file__).parent / 'cell_grid' / 'plots.html').read_text()
    components.html(template.replace('/*PLOTLY*/', get_plotlyjs()).replace('/*PAYLOAD*/', safe(payload)).replace('/*CELL*/', safe(cell)), height=760, scrolling=True)
