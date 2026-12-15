"""Streamlit Community Cloud entry point for the same browser interface."""
import sys
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from inference import Lab, RUN

st.set_page_config(page_title="Lesion Lab", layout="wide", initial_sidebar_state="collapsed")
viewer = declare_component("lesion_lab", path=str(HERE / "web"))


@st.cache_resource
def load_engine():
    return Lab()


with st.spinner("Loading the MAMG inference checkpoint…"):
    engine = load_engine()

reply = st.session_state.get("result")
packet = viewer(key="lesion_studio", ready=True, run=RUN, reply=reply, default=None)
if isinstance(packet, dict):
    if packet.get("clear"):
        if reply:
            del st.session_state.result
            st.rerun()
    elif isinstance(packet.get("id"), str) and packet["id"] != (reply or {}).get("id"):
        try:
            result = engine.upload(packet)
        except ValueError:
            result = {"error": "Check the fields and select a single JPEG or PNG up to 6 MiB and 16 MP."}
        except Exception:
            result = {"error": "Inference failed. Try again or use a saved example."}
        st.session_state.result = dict(result, id=packet["id"])
        st.rerun()
