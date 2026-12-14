"""Look and feel: navy / royal blue / teal on a light background.

Only fixed text and numbers are placed into HTML, and anything dynamic is escaped.
"""
from html import escape

NAVY = "#0B1F44"
BLUE = "#1F4FD8"
TEAL = "#0E9F8E"
RED = "#C8423B"

CSS = f"""
.block-container {{ padding-top: 2rem; max-width: 1180px; }}
.ce-brand {{ font-weight: 800; font-size: 1.35rem; color: {NAVY}; letter-spacing: -0.02em; }}
.ce-brand span {{ color: {TEAL}; }}
.ce-tag {{ color: #5B6B8C; font-size: 0.82rem; margin-top: -0.2rem; }}
.ce-hero {{
  background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 62%, {TEAL} 100%);
  color: #fff; padding: 2.2rem 2rem; border-radius: 18px;
  box-shadow: 0 10px 30px rgba(11, 31, 68, .18); margin-bottom: 1.2rem;
}}
.ce-hero h1 {{ color: #fff; margin: 0 0 .5rem 0; font-size: 2rem; line-height: 1.2; padding: 0; }}
.ce-hero p {{ color: rgba(255,255,255,.9); margin: 0; max-width: 46rem; font-size: 1.02rem; }}
.ce-card {{
  background: #fff; border: 1px solid #E3EAF4; border-radius: 16px;
  padding: 1.1rem 1.2rem; box-shadow: 0 2px 10px rgba(11, 31, 68, .06); min-height: 7.5rem;
}}
.ce-card .ce-label {{ color: #5B6B8C; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; }}
.ce-card .ce-value {{ color: {NAVY}; font-size: 1.35rem; font-weight: 700; margin: .25rem 0; }}
.ce-card .ce-note {{ color: #5B6B8C; font-size: .85rem; }}
.ce-banner {{
  border-radius: 16px; padding: 1.3rem 1.5rem; color: #fff;
  box-shadow: 0 6px 20px rgba(11, 31, 68, .15);
}}
.ce-banner .ce-small {{ opacity: .85; font-size: .85rem; text-transform: uppercase; letter-spacing: .08em; }}
.ce-banner .ce-big {{ font-size: 2.1rem; font-weight: 800; line-height: 1.15; }}
.ce-approved {{ background: linear-gradient(135deg, {TEAL}, #0B7F73); }}
.ce-rejected {{ background: linear-gradient(135deg, {RED}, #9E2F2A); }}
.ce-bar {{ position: relative; height: 16px; background: #E3EAF4; border-radius: 999px; margin: 1.3rem 0 .3rem 0; }}
.ce-bar-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, {BLUE}, {TEAL}); }}
.ce-bar-mid {{ position: absolute; left: 50%; top: -5px; width: 2px; height: 26px; background: {NAVY}; opacity: .55; }}
.ce-bar-scale {{ display: flex; justify-content: space-between; color: #5B6B8C; font-size: .78rem; }}
"""


def inject_css(st):
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def brand_html():
    return (
        '<div class="ce-brand">Cred<span>Explain</span></div>'
        '<div class="ce-tag">Explainable AI credit risk assessment</div>'
    )


def hero_html(title, text):
    return f'<div class="ce-hero"><h1>{escape(title)}</h1><p>{escape(text)}</p></div>'


def card_html(label, value, note):
    return (
        f'<div class="ce-card"><div class="ce-label">{escape(label)}</div>'
        f'<div class="ce-value">{escape(value)}</div><div class="ce-note">{escape(note)}</div></div>'
    )


def result_banner_html(result, probability):
    css_class = "ce-approved" if result == "Approved" else "ce-rejected"
    return (
        f'<div class="ce-banner {css_class}"><div class="ce-small">Model prediction</div>'
        f'<div class="ce-big">{escape(result)}</div>'
        f'<div class="ce-small">Approval probability {probability * 100:.1f}%</div></div>'
    )


def probability_bar_html(probability):
    percent = max(0.0, min(1.0, probability)) * 100
    return (
        f'<div class="ce-bar"><div class="ce-bar-fill" style="width:{percent:.1f}%"></div>'
        '<div class="ce-bar-mid"></div></div>'
        '<div class="ce-bar-scale"><span>0%</span><span>50%</span><span>100%</span></div>'
    )
