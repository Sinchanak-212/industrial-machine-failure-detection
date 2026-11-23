"""
AURALIS | Industrial Intelligence - Design System & CSS.
Meticulously matches the IndustryOS / AI Monitoring design system.
Features a refined midnight-navy canvas, sleek squircle KPI cards with delta pills,
custom charts, and authentic industrial telemetry styling.
"""

AURALIS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --au-bg-canvas: #0A0E17;
    --au-bg-sidebar: #070A10;
    --au-bg-card: #101522;
    --au-bg-card-elevated: #141B2B;
    
    --au-border: rgba(255, 255, 255, 0.06);
    --au-border-focus: rgba(56, 189, 248, 0.35);
    
    --au-cyan: #38BDF8;
    --au-cyan-dim: rgba(56, 189, 248, 0.12);
    
    --au-emerald: #10B981;
    --au-emerald-dim: rgba(16, 185, 129, 0.12);
    
    --au-amber: #F59E0B;
    --au-amber-dim: rgba(245, 158, 11, 0.12);
    
    --au-red: #EF4444;
    --au-red-dim: rgba(239, 68, 68, 0.14);
    
    --au-text-primary: #F8FAFC;
    --au-text-secondary: #94A3B8;
    --au-text-muted: #64748B;
}

/* Global Canvas */
.stApp {
    background-color: var(--au-bg-canvas);
    color: var(--au-text-primary);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Maximized Desktop Viewport */
.block-container {
    max-width: 96% !important;
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Sidebar Matching IndustryOS */
[data-testid="stSidebar"] {
    min-width: 250px !important;
    max-width: 265px !important;
    background-color: var(--au-bg-sidebar) !important;
    border-right: 1px solid var(--au-border) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    max-width: 100% !important;
}

/* Navigation Radios styled like IndustryOS Pills */
.stRadio > div[role="radiogroup"] {
    gap: 4px;
}

.stRadio > div[role="radiogroup"] > label {
    background-color: transparent;
    padding: 8px 12px;
    border-radius: 8px;
    color: var(--au-text-secondary);
    font-size: 0.84rem;
    font-weight: 500;
    transition: all 0.15s ease;
    border: 1px solid transparent;
}

.stRadio > div[role="radiogroup"] > label:hover {
    background-color: rgba(255, 255, 255, 0.03);
    color: var(--au-text-primary);
}

.stRadio > div[role="radiogroup"] > label[data-checked="true"],
.stRadio > div[role="radiogroup"] > label:has(input:checked) {
    background-color: #152033 !important;
    color: var(--au-cyan) !important;
    font-weight: 600 !important;
    border-color: rgba(56, 189, 248, 0.25) !important;
}

/* Top Bar: IndustryOS Header */
.industryos-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 20px;
    flex-wrap: wrap;
    gap: 12px;
}

.industryos-title-area h2 {
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #F8FAFC !important;
    margin: 0 !important;
    line-height: 1.2;
}

.industryos-title-area p {
    font-size: 0.82rem;
    color: var(--au-text-muted);
    margin: 2px 0 0 0;
}

.industryos-actions {
    display: flex;
    align-items: center;
    gap: 10px;
}

.search-pill-box {
    background-color: #101522;
    border: 1px solid var(--au-border);
    border-radius: 9999px;
    padding: 6px 14px;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    color: var(--au-text-muted);
    width: 220px;
}

.icon-button-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background-color: #101522;
    border: 1px solid var(--au-border);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--au-text-secondary);
    cursor: pointer;
    transition: all 0.15s ease;
}

.icon-button-circle:hover {
    border-color: var(--au-cyan);
    color: var(--au-text-primary);
}

.avatar-circle {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: linear-gradient(135deg, #0284C7, #6366F1);
    color: #FFFFFF;
    font-size: 0.75rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* IndustryOS KPI Cards */
.industryos-kpi-card {
    background: linear-gradient(180deg, #121826 0%, #0E131F 100%);
    border: 1px solid var(--au-border);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
    min-height: 120px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.15s ease, transform 0.15s ease;
}

.industryos-kpi-card:hover {
    border-color: rgba(56, 189, 248, 0.3);
    transform: translateY(-1px);
}

.kpi-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.kpi-title-with-icon {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #94A3B8;
}

.kpi-more-dots {
    color: #475569;
    cursor: pointer;
}

.kpi-big-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.1;
    margin: 8px 0 6px 0;
}

.kpi-delta-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    width: fit-content;
}

.pill-green {
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
}

.pill-red {
    background: rgba(239, 68, 68, 0.12);
    color: #F87171;
}

.pill-amber {
    background: rgba(245, 158, 11, 0.12);
    color: #FBBF24;
}

.pill-cyan {
    background: rgba(56, 189, 248, 0.12);
    color: #38BDF8;
}

/* IndustryOS Panels */
.industryos-panel {
    background: linear-gradient(180deg, #111724 0%, #0D121D 100%);
    border: 1px solid var(--au-border);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.4);
    height: 100%;
}

.panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
}

.panel-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F8FAFC;
}

.panel-link {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--au-cyan);
    text-decoration: none;
    cursor: pointer;
}

/* Recent Alert Card in IndustryOS */
.alert-row-item {
    background-color: #0A0E17;
    border: 1px solid var(--au-border);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.alert-icon-squircle {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.alert-squircle-red {
    background: rgba(239, 68, 68, 0.12);
    color: #EF4444;
}

.alert-squircle-amber {
    background: rgba(245, 158, 11, 0.12);
    color: #F59E0B;
}

.alert-squircle-cyan {
    background: rgba(56, 189, 248, 0.12);
    color: #38BDF8;
}

.alert-text-col {
    flex: 1;
    min-width: 0;
}

.alert-main-title {
    font-size: 0.8rem;
    font-weight: 600;
    color: #F1F5F9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.alert-sub-meta {
    font-size: 0.72rem;
    color: #64748B;
    margin-top: 1px;
}

/* Device Status Table in IndustryOS */
.device-row-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
}

.device-row-item:last-child {
    border-bottom: none;
}

.device-left {
    display: flex;
    flex-direction: column;
}

.device-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: #F1F5F9;
}

.device-location {
    font-size: 0.72rem;
    color: #64748B;
}

.device-right {
    display: flex;
    align-items: center;
    gap: 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
}

/* Streamlit Buttons styled like IndustryOS */
.stButton > button {
    background-color: #141B2B !important;
    color: var(--au-text-primary) !important;
    border: 1px solid var(--au-border) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 7px 16px !important;
    transition: all 0.15s ease !important;
}

.stButton > button:hover {
    border-color: var(--au-cyan) !important;
    background-color: #1A2438 !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
    border-color: #38BDF8 !important;
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0369A1 0%, #075985 100%) !important;
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.3) !important;
}

/* Dataframe clean styling */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--au-border);
    border-radius: 8px;
    overflow: hidden;
}
</style>
"""
