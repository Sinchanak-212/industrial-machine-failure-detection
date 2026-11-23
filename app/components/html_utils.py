"""
AURALIS HTML Rendering Utility.
Ensures custom industrial HTML components render cleanly into the DOM
without being parsed as indented markdown code blocks.
"""

import textwrap
import streamlit as st


def render_html(html_str: str):
    """
    Renders pure HTML into Streamlit.
    Dedents and strips the string to guarantee no leading 4-space markdown indentation.
    Uses native st.html() when supported.
    """
    cleaned = textwrap.dedent(html_str).strip()
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)

