import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from io import StringIO
from scipy.interpolate import griddata

# Import the geophysical engine
from ves_engine import (
    apparent_resistivity_schlumberger,
    apparent_resistivity_wenner,
    invert_ves,
    get_rms_error,
    compute_2d_sensitivities,
    forward_model_2d
)

# 1. Page Configuration
st.set_page_config(
    page_title="Geoelectrical Resistivity Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Session State Initialization
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

if "app_mode" not in st.session_state:
    st.session_state.app_mode = "1D VES Interpretation"

# 1D States
if "num_layers" not in st.session_state:
    st.session_state.num_layers = 3

if "thicknesses" not in st.session_state:
    st.session_state.thicknesses = [3.0, 6.0]

if "resistivities" not in st.session_state:
    st.session_state.resistivities = [150.0, 15.0, 300.0]

if "selected_preset" not in st.session_state:
    st.session_state.selected_preset = "H-Type (Dry/Clay/Wet)"

if "inversion_result" not in st.session_state:
    st.session_state.inversion_result = None

# Spacings (AB/2) for standard datasets
PRESET_SPACINGS = [1.0, 1.5, 2.2, 3.2, 4.7, 6.8, 10.0, 15.0, 22.0, 32.0, 47.0, 68.0, 100.0]

# Presets mapping
PRESETS = {
    "H-Type (Dry/Clay/Wet)": {
        "spacings": PRESET_SPACINGS,
        "rho_obs": [149.01, 146.85, 141.06, 127.54, 101.23, 68.02, 41.54, 35.81, 45.85, 62.47, 84.6, 110.56, 141.86],
        "array": "Schlumberger",
        "description": "High-Low-High resistivity curve representing dry sand/soil (top), an intermediate clay or water table layer (middle), and fresh water aquifer / bedrock (bottom).",
        "true_model": {"h": [3.0, 6.0], "rho": [150.0, 15.0, 300.0]}
    },
    "K-Type (Dry Sand Wedge)": {
        "spacings": PRESET_SPACINGS,
        "rho_obs": [50.17, 50.56, 51.69, 54.68, 62.07, 76.02, 98.14, 124.5, 142.61, 142.37, 116.82, 76.71, 41.18],
        "array": "Schlumberger",
        "description": "Low-High-Low resistivity curve representing clayey soil (top), a dry gravel/sand lens (middle), and wet clay/shale bedrock (bottom).",
        "true_model": {"h": [4.0, 8.0], "rho": [50.0, 500.0, 20.0]}
    },
    "A-Type (Gradual Increase)": {
        "spacings": PRESET_SPACINGS,
        "rho_obs": [30.05, 30.15, 30.46, 31.33, 33.68, 38.84, 49.03, 66.26, 89.87, 122.24, 167.43, 223.56, 295.43],
        "array": "Schlumberger",
        "description": "Monotonically increasing resistivity curve representing clayey soil (top), weathered sandstone (middle), and granite bedrock (bottom).",
        "true_model": {"h": [5.0, 10.0], "rho": [30.0, 150.0, 800.0]}
    },
    "Q-Type (Gradual Decrease)": {
        "spacings": PRESET_SPACINGS,
        "rho_obs": [399.74, 399.13, 397.32, 392.19, 377.93, 345.89, 283.26, 193.59, 115.05, 60.55, 27.43, 14.25, 10.94],
        "array": "Schlumberger",
        "description": "Monotonically decreasing resistivity curve representing sand (top), clay (middle), and highly saline groundwater aquifer (bottom).",
        "true_model": {"h": [6.0, 12.0], "rho": [400.0, 100.0, 10.0]}
    }
}

# 3. Theme Toggle handling
def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"

IS_DARK = st.session_state.theme == "dark"

# 4. Inject CSS variables & Styles
css_theme = f"""
<style>
:root {{
    --bg: {"#09090b" if IS_DARK else "#ffffff"};
    --bg-subtle: {"#0c0c0f" if IS_DARK else "#f9fafb"};
    --card: {"#0c0c0f" if IS_DARK else "#ffffff"};
    --card-hover: {"#131316" if IS_DARK else "#f4f4f5"};
    --border: {"#1e1e24" if IS_DARK else "#e4e4e7"};
    --border-subtle: {"#16161a" if IS_DARK else "#f0f0f2"};
    --text: {"#fafafa" if IS_DARK else "#09090b"};
    --text-muted: #71717a;
    --text-dim: {"#52525b" if IS_DARK else "#a1a1aa"};
    --accent: #2563eb;
    --shadow: {"none" if IS_DARK else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)"};
    --radius: 10px;
}}

/* Global resets */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {{
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', -apple-system, sans-serif !important;
}}

.block-container {{
    padding: 1.5rem 2.5rem 2.5rem !important;
    max-width: 1440px !important;
}}

/* Custom container styles */
.brand {{
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 8px;
}}

.subtitle {{
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 1rem;
}}

.metric-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}}
.metric-label {{
    font-size: 0.72rem;
    color: var(--text-muted);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}
.metric-value {{
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.02em;
    margin-top: 0.2rem;
}}

.chart-wrap {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.25rem;
}}
.chart-title {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text);
}}
.chart-subtitle {{
    font-size: 0.72rem;
    color: var(--text-dim);
    margin-bottom: 0.8rem;
}}

/* Tabs customization */
button[data-baseweb="tab"] {{
    background: transparent !important;
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.5rem 0.85rem !important;
    border: 1px solid transparent !important;
    border-radius: 6px !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--text) !important;
    background: var(--card) !important;
    border-color: var(--border) !important;
}}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
    display: none !important;
}}
[data-baseweb="tab-list"] {{
    gap: 4px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 3px;
    margin-bottom: 1rem;
}}

/* Custom Data Table */
.data-table {{
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.8rem;
    margin-top: 0.5rem;
}}
.data-table th {{
    text-align: left;
    padding: 0.55rem 0.75rem;
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--border);
    background: var(--bg-subtle);
}}
.data-table td {{
    padding: 0.55rem 0.75rem;
    color: var(--text);
    border-bottom: 1px solid var(--border-subtle);
}}
.data-table tr:last-child td {{
    border-bottom: none;
}}

/* Badges */
.badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
}}
.badge-green {{
    color: {"#22c55e" if IS_DARK else "#16a34a"};
    background: {"rgba(34,197,94,0.12)" if IS_DARK else "rgba(22,163,74,0.08)"};
}}
.badge-blue {{
    color: var(--accent);
    background: rgba(37,99,235,0.1);
}}
.badge-warn {{
    color: #eab308;
    background: rgba(234,179,8,0.1);
}}

[data-testid="stHorizontalBlock"] {{
    gap: 1.5rem !important;
}}
</style>
"""
st.markdown(css_theme, unsafe_allow_html=True)

# 5. Header Bar with Application Mode selection
head_left, head_right = st.columns([7, 5])
with head_left:
    st.markdown("""
    <div class="brand">
        ⚡ Geoelectrical Resistivity Studio
    </div>
    <div class="subtitle">
        1D Vertical Electrical Sounding & 2D Tomography Simulation Suite
    </div>
    """, unsafe_allow_html=True)
with head_right:
    col_mode, col_theme = st.columns([8, 4])
    with col_mode:
        app_mode = st.selectbox(
            "Application Mode:",
            ["1D VES Interpretation", "2D ERT Section Simulator"],
            index=0 if st.session_state.app_mode == "1D VES Interpretation" else 1,
            label_visibility="collapsed"
        )
        if app_mode != st.session_state.app_mode:
            st.session_state.app_mode = app_mode
            st.rerun()
    with col_theme:
        theme_label = "☀️ Light" if IS_DARK else "🌙 Dark"
        st.button(theme_label, on_click=toggle_theme, use_container_width=True)

st.markdown("---")

# ==============================================================================
# MODE 1: 1D VES INTERPRETATION STUDIO
# ==============================================================================
if st.session_state.app_mode == "1D VES Interpretation":
    col_left, col_right = st.columns([5, 7])
    
    # --- LEFT COLUMN: DATA INGESTION & MODEL PARAMETERS ---
    with col_left:
        st.subheader("1. Data Ingestion")
        
        # Preset Selector
        selected_p = st.selectbox(
            "Choose standard geological example:",
            list(PRESETS.keys()),
            index=list(PRESETS.keys()).index(st.session_state.selected_preset)
        )
        
        if selected_p != st.session_state.selected_preset:
            st.session_state.selected_preset = selected_p
            preset_info = PRESETS[selected_p]
            true_model = preset_info["true_model"]
            st.session_state.num_layers = len(true_model["rho"])
            st.session_state.thicknesses = list(true_model["h"])
            st.session_state.resistivities = list(true_model["rho"])
            st.session_state.inversion_result = None
            st.rerun()
            
        preset_data = PRESETS[st.session_state.selected_preset]
        st.info(f"**Description**: {preset_data['description']}")
        
        # Option to upload custom CSV
        upload_tab, manual_tab = st.tabs(["📂 File Upload", "✏️ Paste Spacings & Rho_a"])
        
        with upload_tab:
            uploaded_file = st.file_uploader(
                "Upload CSV file (AB/2 and Apparent Resistivity columns):", 
                type=["csv", "txt"]
            )
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    ab2_col = [col for col in df.columns if any(x in col.lower() for x in ["ab2", "ab/2", "spacing", "depth"])][0]
                    rho_col = [col for col in df.columns if any(x in col.lower() for x in ["rho", "rho_a", "apparent", "resistivity"])][0]
                    
                    spacings = df[ab2_col].dropna().values.astype(float)
                    rho_obs = df[rho_col].dropna().values.astype(float)
                    array_type = "Schlumberger"
                except Exception as e:
                    st.error(f"Error parsing uploaded file: {e}")
                    spacings = np.array(preset_data["spacings"])
                    rho_obs = np.array(preset_data["rho_obs"])
                    array_type = preset_data["array"]
            else:
                spacings = np.array(preset_data["spacings"])
                rho_obs = np.array(preset_data["rho_obs"])
                array_type = preset_data["array"]
                
        with manual_tab:
            default_csv = "AB/2,Rho_a\n" + "\n".join(f"{s},{r}" for s, r in zip(preset_data["spacings"], preset_data["rho_obs"]))
            csv_text = st.text_area(
                "Modify data (comma-separated):",
                value=default_csv,
                height=120
            )
            if uploaded_file is None:
                try:
                    df_manual = pd.read_csv(StringIO(csv_text))
                    spacings = df_manual.iloc[:, 0].dropna().values.astype(float)
                    rho_obs = df_manual.iloc[:, 1].dropna().values.astype(float)
                    array_type = "Schlumberger"
                except Exception as e:
                    st.warning(f"Error parsing manual inputs: {e}. Falling back to default preset.")
                    spacings = np.array(preset_data["spacings"])
                    rho_obs = np.array(preset_data["rho_obs"])
                    array_type = preset_data["array"]

        array_type = st.radio("Resistivity Electrode Configuration:", ["Schlumberger", "Wenner"], index=0 if array_type == "Schlumberger" else 1)

        st.markdown("---")
        st.subheader("2. Layer Model Parameters (Initial Guess)")
        
        num_l = st.number_input(
            "Number of subsurface layers:",
            min_value=2,
            max_value=5,
            value=st.session_state.num_layers
        )
        
        if num_l != st.session_state.num_layers:
            st.session_state.num_layers = num_l
            if len(st.session_state.thicknesses) < num_l - 1:
                st.session_state.thicknesses += [10.0] * (num_l - 1 - len(st.session_state.thicknesses))
            else:
                st.session_state.thicknesses = st.session_state.thicknesses[:num_l - 1]
                
            if len(st.session_state.resistivities) < num_l:
                st.session_state.resistivities += [100.0] * (num_l - len(st.session_state.resistivities))
            else:
                st.session_state.resistivities = st.session_state.resistivities[:num_l]
            st.session_state.inversion_result = None
            st.rerun()

        thick_inputs = []
        rho_inputs = []
        
        st.markdown("**Thickness (meters)** and **Resistivity (ohm-meters)** controls:")
        
        for i in range(num_l):
            st.markdown(f"**Layer {i+1}**")
            col_t, col_r = st.columns(2)
            
            if i < num_l - 1:
                with col_t:
                    h_val = st.slider(
                        f"Thickness h{i+1} (m)",
                        min_value=0.1,
                        max_value=100.0,
                        value=float(st.session_state.thicknesses[i]),
                        step=0.1,
                        key=f"h_slide_{i}"
                    )
                    thick_inputs.append(h_val)
            else:
                with col_t:
                    st.markdown("<div style='padding-top:28px; color:gray; font-size:0.8rem;'>Infinite Thickness (Half-space)</div>", unsafe_allow_html=True)
                    
            with col_r:
                log_r = st.toggle("Log scale", value=True, key=f"log_r_toggle_{i}")
                if log_r:
                    cur_val = float(st.session_state.resistivities[i])
                    cur_log = np.log10(max(0.1, min(cur_val, 10000.0)))
                    log_val = st.slider(
                        f"Resistivity ρ{i+1} (Ωm)",
                        min_value=0.0,
                        max_value=4.0,
                        value=cur_log,
                        step=0.01,
                        format="10^%.2f",
                        key=f"rho_slide_log_{i}"
                    )
                    rho_val = float(10**log_val)
                else:
                    rho_val = st.slider(
                        f"Resistivity ρ{i+1} (Ωm)",
                        min_value=1.0,
                        max_value=1000.0,
                        value=float(st.session_state.resistivities[i]),
                        step=1.0,
                        key=f"rho_slide_lin_{i}"
                    )
                rho_inputs.append(rho_val)
                
        st.session_state.thicknesses = thick_inputs
        st.session_state.resistivities = rho_inputs
        
        if array_type == "Schlumberger":
            rho_calc_manual = apparent_resistivity_schlumberger(spacings, thick_inputs, rho_inputs)
        else:
            rho_calc_manual = apparent_resistivity_wenner(spacings, thick_inputs, rho_inputs)
            
        manual_rms = get_rms_error(rho_obs, rho_calc_manual)

        st.markdown("---")
        st.subheader("3. Automatic 1D Inversion")
        
        if st.button("🚀 Run Auto-Inversion", use_container_width=True):
            with st.spinner("Optimizing model layer parameters..."):
                try:
                    res = invert_ves(
                        spacings=spacings,
                        rho_obs=rho_obs,
                        num_layers=num_l,
                        initial_thicknesses=thick_inputs,
                        initial_resistivities=rho_inputs,
                        array_type=array_type
                    )
                    st.session_state.inversion_result = res
                except Exception as e:
                    st.error(f"Inversion failed: {e}")
                    
        if st.session_state.inversion_result is not None:
            inv_res = st.session_state.inversion_result
            st.success(f"Inversion completed! Final RMS Error: **{inv_res['rms']:.2f}%**")
            
            if st.button("Apply Optimized Parameters to Sliders", use_container_width=True):
                st.session_state.thicknesses = inv_res["thicknesses"]
                st.session_state.resistivities = inv_res["resistivities"]
                st.session_state.inversion_result = None
                st.rerun()

    # --- RIGHT COLUMN: VISUALIZATIONS & REPORT ---
    with col_right:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Configuration</div>
                <div class="metric-value" style="font-size:1.15rem;">{array_type} Array</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Manual Model RMS</div>
                <div class="metric-value">{manual_rms:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            if st.session_state.inversion_result is not None:
                status_text = f"{st.session_state.inversion_result['rms']:.2f}%"
                badge_class = "badge-green"
            else:
                status_text = "Not Run"
                badge_class = "badge-warn"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Inverted Model RMS</div>
                <div class="metric-value">{status_text} <span class="badge {badge_class}" style="font-size:0.65rem; vertical-align:middle;">{ "Ready" if status_text != "Not Run" else "Idle" }</span></div>
            </div>
            """, unsafe_allow_html=True)

        vis_tab1, vis_tab2, vis_tab3 = st.tabs(["📈 Sounding Curve Plot", "🧱 Layered Subsurface Model", "📋 Data Comparison Table"])
        
        with vis_tab1:
            st.markdown("""
            <div class="chart-title">Observed vs. Calculated Apparent Resistivity</div>
            <div class="chart-subtitle">Logarithmic scale sounding curve (apparent resistivity against electrode spacing)</div>
            """, unsafe_allow_html=True)
            
            fig_curve = go.Figure()
            fig_curve.add_trace(go.Scatter(
                x=spacings, y=rho_obs, mode='markers', name='Observed Data',
                marker=dict(size=8, color='#dc2626' if not IS_DARK else '#ef4444', symbol='circle'),
            ))
            fig_curve.add_trace(go.Scatter(
                x=spacings, y=rho_calc_manual, mode='lines', name=f'Manual Model (RMS: {manual_rms:.2f}%)',
                line=dict(color='#2563eb', width=2, dash='dash'),
            ))
            if st.session_state.inversion_result is not None:
                fig_curve.add_trace(go.Scatter(
                    x=spacings, y=st.session_state.inversion_result["calculated_rho"], mode='lines',
                    name=f'Inverted Model (RMS: {st.session_state.inversion_result["rms"]:.2f}%)',
                    line=dict(color='#16a34a' if not IS_DARK else '#22c55e', width=2.5),
                ))
            PLOT_LAYOUT = dict(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans, sans-serif", color="#71717a" if not IS_DARK else "#a1a1aa", size=11),
                margin=dict(l=50, r=20, t=10, b=40),
                xaxis=dict(
                    type='log', title=dict(text="Spacing (AB/2 or a) [meters]", font=dict(size=12)),
                    gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    zerolinecolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    tickfont=dict(size=10, color="#71717a"),
                ),
                yaxis=dict(
                    type='log', title=dict(text="Apparent Resistivity (ρa) [Ωm]", font=dict(size=12)),
                    gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    zerolinecolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    tickfont=dict(size=10, color="#71717a"),
                ),
                legend=dict(
                    x=0.02, y=0.02,
                    bgcolor="rgba(255,255,255,0.8)" if not IS_DARK else "rgba(9,9,11,0.8)",
                    bordercolor="rgba(0,0,0,0.1)" if not IS_DARK else "rgba(255,255,255,0.1)",
                    borderwidth=1
                ),
                height=400
            )
            fig_curve.update_layout(PLOT_LAYOUT)
            st.plotly_chart(fig_curve, use_container_width=True, config={"displayModeBar": False})
            
        with vis_tab2:
            st.markdown("""
            <div class="chart-title">Subsurface Resistivity Depth Profile</div>
            <div class="chart-subtitle">Step plot of true resistivity versus layer depth (depth increases downwards)</div>
            """, unsafe_allow_html=True)
            
            fig_model = go.Figure()
            
            def get_step_profile(h_list, rho_list, max_depth=None):
                depths = [0.0]
                current_d = 0.0
                for h in h_list:
                    current_d += h
                    depths.append(current_d)
                if max_depth is None:
                    max_depth = max(depths[-1] * 1.5, depths[-1] + 10.0, 20.0)
                depths.append(max_depth)
                y_steps = []
                x_steps = []
                for k in range(len(rho_list)):
                    y_steps.extend([depths[k], depths[k+1]])
                    x_steps.extend([rho_list[k], rho_list[k]])
                return x_steps, y_steps

            all_depths = [sum(thick_inputs)]
            if st.session_state.inversion_result is not None:
                all_depths.append(sum(st.session_state.inversion_result["thicknesses"]))
            if "true_model" in preset_data:
                all_depths.append(sum(preset_data["true_model"]["h"]))
            max_d = max(all_depths) * 1.3
            
            if "true_model" in preset_data:
                x_t, y_t = get_step_profile(preset_data["true_model"]["h"], preset_data["true_model"]["rho"], max_depth=max_d)
                fig_model.add_trace(go.Scatter(
                    x=x_t, y=y_t, mode='lines', name='Preset Reference Model',
                    line=dict(color='rgba(113,113,122,0.4)', width=3),
                ))

            x_m, y_m = get_step_profile(thick_inputs, rho_inputs, max_depth=max_d)
            fig_model.add_trace(go.Scatter(
                x=x_m, y=y_m, mode='lines', name='Manual Model',
                line=dict(color='#2563eb', width=2),
            ))
            
            if st.session_state.inversion_result is not None:
                x_inv, y_inv = get_step_profile(
                    st.session_state.inversion_result["thicknesses"],
                    st.session_state.inversion_result["resistivities"],
                    max_depth=max_d
                )
                fig_model.add_trace(go.Scatter(
                    x=x_inv, y=y_inv, mode='lines', name='Inverted Model',
                    line=dict(color='#16a34a' if not IS_DARK else '#22c55e', width=2.5),
                ))
                
            MODEL_LAYOUT = dict(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="DM Sans, sans-serif", color="#71717a" if not IS_DARK else "#a1a1aa", size=11),
                margin=dict(l=50, r=20, t=10, b=40),
                xaxis=dict(
                    type='log', title=dict(text="True Resistivity (ρ) [Ωm]", font=dict(size=12)),
                    gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    zerolinecolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    tickfont=dict(size=10, color="#71717a"),
                ),
                yaxis=dict(
                    autorange='reversed', title=dict(text="Depth [meters]", font=dict(size=12)),
                    gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    zerolinecolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                    tickfont=dict(size=10, color="#71717a"),
                ),
                legend=dict(
                    x=0.02, y=0.02,
                    bgcolor="rgba(255,255,255,0.8)" if not IS_DARK else "rgba(9,9,11,0.8)",
                    bordercolor="rgba(0,0,0,0.1)" if not IS_DARK else "rgba(255,255,255,0.1)",
                    borderwidth=1
                ),
                height=400
            )
            fig_model.update_layout(MODEL_LAYOUT)
            st.plotly_chart(fig_model, use_container_width=True, config={"displayModeBar": False})
            
        with vis_tab3:
            st.markdown("""
            <div class="chart-title">Data and Residual Comparison</div>
            <div class="chart-subtitle">Residual percentages for observed versus calculated apparent resistivity</div>
            """, unsafe_allow_html=True)
            
            table_rows = []
            for j in range(len(spacings)):
                s = spacings[j]
                obs = rho_obs[j]
                calc_m = rho_calc_manual[j]
                res_m = (obs - calc_m) / obs * 100.0
                
                calc_i = ""
                res_i = ""
                if st.session_state.inversion_result is not None:
                    calc_i_val = st.session_state.inversion_result["calculated_rho"][j]
                    calc_i = f"{calc_i_val:.2f}"
                    res_i = f"{((obs - calc_i_val) / obs * 100.0):.2f}%"
                    
                table_rows.append(f"""
                <tr>
                    <td>{s:.2f}</td>
                    <td>{obs:.2f}</td>
                    <td style="color:#2563eb;">{calc_m:.2f}</td>
                    <td style="color:#2563eb;">{res_m:.2f}%</td>
                    <td style="color:#16a34a;">{calc_i}</td>
                    <td style="color:#16a34a;">{res_i}</td>
                </tr>
                """)
                
            st.markdown(f"""
            <table class="data-table">
                <thead>
                    <tr>
                        <th>AB/2 or a (m)</th>
                        <th>Observed ρa (Ωm)</th>
                        <th>Manual ρa (Ωm)</th>
                        <th>Manual Residual</th>
                        <th>Inverted ρa (Ωm)</th>
                        <th>Inverted Residual</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(table_rows)}
                </tbody>
            </table>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("4. Results and Parameter Summary")
        
        col_sum1, col_sum2 = st.columns(2)
        
        with col_sum1:
            st.markdown("**Manual Model Parameters:**")
            sum_rows = []
            d_val = 0.0
            for k in range(num_l):
                r = rho_inputs[k]
                if k < num_l - 1:
                    t = thick_inputs[k]
                    d_str = f"{d_val:.1f} to {(d_val + t):.1f} m"
                    d_val += t
                    t_str = f"{t:.1f} m"
                else:
                    t_str = "∞"
                    d_str = f"> {d_val:.1f} m"
                sum_rows.append(f"<tr><td>Layer {k+1}</td><td>{t_str}</td><td>{d_str}</td><td>**{r:.2f} Ωm**</td></tr>")
                
            st.markdown(f"""
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Layer</th>
                        <th>Thickness</th>
                        <th>Depth Range</th>
                        <th>Resistivity</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(sum_rows)}
                </tbody>
            </table>
            """, unsafe_allow_html=True)
            
        with col_sum2:
            st.markdown("**Optimized Inverted Parameters:**")
            if st.session_state.inversion_result is not None:
                inv_res = st.session_state.inversion_result
                sum_rows_i = []
                d_val_i = 0.0
                for k in range(num_l):
                    r_i = inv_res["resistivities"][k]
                    if k < num_l - 1:
                        t_i = inv_res["thicknesses"][k]
                        d_str_i = f"{d_val_i:.1f} to {(d_val_i + t_i):.1f} m"
                        d_val_i += t_i
                        t_str_i = f"{t_i:.2f} m"
                    else:
                        t_str_i = "∞"
                        d_str_i = f"> {d_val_i:.1f} m"
                    sum_rows_i.append(f"<tr><td>Layer {k+1}</td><td>{t_str_i}</td><td>{d_str_i}</td><td>**{r_i:.2f} Ωm**</td></tr>")
                    
                st.markdown(f"""
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Layer</th>
                            <th>Thickness</th>
                            <th>Depth Range</th>
                            <th>Resistivity</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(sum_rows_i)}
                    </tbody>
                </table>
                """, unsafe_allow_html=True)
            else:
                st.info("Run the auto-inversion solver to view optimized subsurface parameter details.")

        st.markdown("")
        st.markdown("**Export and Report Generation:**")
        export_layers = []
        for k in range(num_l):
            r_m = rho_inputs[k]
            t_m = thick_inputs[k] if k < num_l - 1 else np.inf
            r_i = st.session_state.inversion_result["resistivities"][k] if st.session_state.inversion_result else np.nan
            t_i = st.session_state.inversion_result["thicknesses"][k] if (st.session_state.inversion_result and k < num_l - 1) else (np.inf if k == num_l - 1 else np.nan)
            export_layers.append({
                "Layer": k + 1,
                "Manual_Thickness_m": t_m,
                "Manual_Resistivity_OhmM": r_m,
                "Inverted_Thickness_m": t_i,
                "Inverted_Resistivity_OhmM": r_i
            })
        df_export_model = pd.DataFrame(export_layers)
        csv_model = df_export_model.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="💾 Export Layer Model Parameters (CSV)",
            data=csv_model,
            file_name="interpreted_layer_model.csv",
            mime="text/csv",
            use_container_width=True
        )

# ==============================================================================
# MODE 2: 2D ERT TOMOGRAPHY SIMULATOR
# ==============================================================================
else:
    # 2D layout
    col_left, col_right = st.columns([5, 7])
    
    # Cache setup configuration for measurements and sensitivities
    @st.cache_resource
    def get_2d_setup(array_name):
        electrodes = np.linspace(0.0, 30.0, 24)
        measurements = []
        if array_name == "Wenner Array":
            for a in [1, 2, 3, 4, 5, 6]:
                for i in range(len(electrodes) - 3 * a):
                    A = electrodes[i]
                    M = electrodes[i + a]
                    N = electrodes[i + 2 * a]
                    B = electrodes[i + 3 * a]
                    measurements.append((A, B, M, N, a))
        else: # Dipole-Dipole
            for n in [1, 2, 3, 4, 5, 6]:
                for i in range(len(electrodes) - (2 + n)):
                    A = electrodes[i]
                    B = electrodes[i + 1]
                    M = electrodes[i + 1 + n]
                    N = electrodes[i + 2 + n]
                    measurements.append((A, B, M, N, n))
                    
        # Define grid cells
        cell_x = np.linspace(0.25, 29.75, 60)
        cell_z = np.linspace(0.25, 14.75, 30)
        
        # Precompute sensitivities
        sens = compute_2d_sensitivities(electrodes, measurements, cell_x, cell_z, eps=0.25)
        
        # Midpoints and pseudo-depths for plotting
        midpoints = []
        pseudo_depths = []
        for xA, xB, xM, xN, val in measurements:
            x_mid = (xA + xB + xM + xN) / 4.0
            if array_name == "Wenner Array":
                z_pseudo = 0.519 * val * 1.25
            else:
                z_pseudo = 0.416 * (val + 0.5) * 1.25
            midpoints.append(x_mid)
            pseudo_depths.append(z_pseudo)
            
        return electrodes, measurements, cell_x, cell_z, sens, np.array(midpoints), np.array(pseudo_depths)
        
    with col_left:
        st.subheader("1. 2D Survey Setup")
        array_2d = st.radio("Electrode Array Geometry:", ["Wenner Array", "Dipole-Dipole Array"], horizontal=True)
        
        # Load survey layout and precomputed sensitivities
        electrodes, measurements, cell_x, cell_z, sens_matrix, x_mids, z_pseudos = get_2d_setup(array_2d)
        
        st.markdown(f"**Survey parameters**: 24 electrodes along a 30m profile. **Total measurements**: {len(measurements)} configurations.")
        
        st.markdown("---")
        st.subheader("2. Subsurface Anomaly Configuration")
        
        anomaly_type = st.selectbox(
            "Geological structure type:",
            ["Karst Cave (Air-filled cavity)", "Conductive Clay Plume", "Vertical Fault Bedrock", "Intrusive Vertical Dike"]
        )
        
        rho_bg = st.slider("Background Resistivity (Ωm)", min_value=10.0, max_value=1000.0, value=100.0, step=10.0)
        
        # Setup sliders based on target anomaly type
        nx, nz = len(cell_x), len(cell_z)
        X, Z = np.meshgrid(cell_x, cell_z)
        rho_grid = np.full((nz, nx), rho_bg)
        
        if anomaly_type == "Karst Cave (Air-filled cavity)":
            col_x, col_z = st.columns(2)
            with col_x:
                xc = st.slider("Cave Center X (m)", min_value=2.0, max_value=28.0, value=15.0, step=0.5)
            with col_z:
                zc = st.slider("Cave Depth Z (m)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)
            R = st.slider("Cave Radius (m)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
            rho_anomaly = st.slider("Cave Resistivity (Ωm)", min_value=500.0, max_value=5000.0, value=3000.0, step=100.0)
            
            mask = (X - xc)**2 + (Z - zc)**2 <= R**2
            rho_grid[mask] = rho_anomaly
            
        elif anomaly_type == "Conductive Clay Plume":
            col_x, col_z = st.columns(2)
            with col_x:
                xc = st.slider("Plume Center X (m)", min_value=2.0, max_value=28.0, value=15.0, step=0.5)
            with col_z:
                zc = st.slider("Plume Depth Z (m)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)
            R = st.slider("Plume Radius (m)", min_value=0.5, max_value=6.0, value=2.5, step=0.1)
            rho_anomaly = st.slider("Plume Resistivity (Ωm)", min_value=1.0, max_value=50.0, value=10.0, step=1.0)
            
            mask = (X - xc)**2 + (Z - zc)**2 <= R**2
            rho_grid[mask] = rho_anomaly
            
        elif anomaly_type == "Vertical Fault Bedrock":
            xf = st.slider("Fault Plane Location X (m)", min_value=5.0, max_value=25.0, value=15.0, step=0.5)
            col_z1, col_z2 = st.columns(2)
            with col_z1:
                z1 = st.slider("Bedrock Depth Left (m)", min_value=1.0, max_value=12.0, value=4.0, step=0.5)
            with col_z2:
                z2 = st.slider("Bedrock Depth Right (m)", min_value=1.0, max_value=12.0, value=9.0, step=0.5)
                
            rho_soil = st.slider("Overburden Soil Resistivity (Ωm)", min_value=10.0, max_value=300.0, value=150.0, step=10.0)
            rho_rock = st.slider("Bedrock Resistivity (Ωm)", min_value=500.0, max_value=2000.0, value=1000.0, step=50.0)
            
            rho_grid = np.full((nz, nx), rho_soil)
            mask_left = (X < xf) & (Z >= z1)
            mask_right = (X >= xf) & (Z >= z2)
            rho_grid[mask_left | mask_right] = rho_rock
            
        elif anomaly_type == "Intrusive Vertical Dike":
            xd = st.slider("Dike Location X (m)", min_value=5.0, max_value=25.0, value=15.0, step=0.5)
            w = st.slider("Dike Width (m)", min_value=1.0, max_value=8.0, value=3.0, step=0.5)
            rho_dike = st.slider("Dike Resistivity (Ωm)", min_value=500.0, max_value=3000.0, value=1500.0, step=100.0)
            
            col_top, col_bot = st.columns(2)
            with col_top:
                rho_top = st.slider("Top Layer Resistivity (Ωm)", min_value=10.0, max_value=300.0, value=150.0, step=10.0)
            with col_bot:
                rho_bottom = st.slider("Bottom Layer Resistivity (Ωm)", min_value=5.0, max_value=150.0, value=40.0, step=5.0)
            z_int = st.slider("Interface Depth (m)", min_value=2.0, max_value=10.0, value=6.0, step=0.5)
            
            # Layered background
            rho_grid = np.where(Z < z_int, rho_top, rho_bottom)
            # Dike intrusion
            mask_dike = (X >= xd - w/2.0) & (X <= xd + w/2.0)
            rho_grid[mask_dike] = rho_dike
            
        # Run 2D forward modeling on the fly
        rho_calc_2d = forward_model_2d(rho_grid, sens_matrix, rho_bg)
        
    with col_right:
        st.subheader("3. 2D Imaging Plots")
        
        # --- PLOT 1: SUBSURFACE RESISTIVITY GRID ---
        st.markdown("""
        <div class="chart-title">True Subsurface Resistivity Section</div>
        <div class="chart-subtitle">Cross-section showing true resistivity distribution (electrodes shown as top dots)</div>
        """, unsafe_allow_html=True)
        
        fig_true = go.Figure()
        
        # Logarithmic color mapping
        log_rho = np.log10(rho_grid)
        
        fig_true.add_trace(go.Heatmap(
            x=cell_x,
            y=cell_z,
            z=log_rho,
            colorscale='RdBu_r',
            zmin=1.0, zmax=4.0, # Range from 10 to 10000 ohm-m
            hoverongaps=False,
            colorbar=dict(
                title=dict(text="Resistivity [Ωm]", font=dict(size=10)),
                tickvals=[1, 2, 3, 4],
                ticktext=["10", "100", "1000", "10000"],
                thickness=15,
                len=0.8
            )
        ))
        
        # Overlay electrodes
        fig_true.add_trace(go.Scatter(
            x=electrodes,
            y=np.zeros_like(electrodes),
            mode='markers',
            name='Electrodes',
            marker=dict(size=6, color='black', symbol='square'),
            showlegend=False
        ))
        
        layout_true = dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans, sans-serif", color="#71717a" if not IS_DARK else "#a1a1aa", size=10),
            margin=dict(l=40, r=10, t=10, b=40),
            xaxis=dict(
                title=dict(text="Horizontal Spacing [meters]", font=dict(size=11)),
                gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                tickfont=dict(size=9),
            ),
            yaxis=dict(
                autorange='reversed', # depth down
                title=dict(text="Depth [meters]", font=dict(size=11)),
                gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                tickfont=dict(size=9),
            ),
            height=300
        )
        fig_true.update_layout(layout_true)
        st.plotly_chart(fig_true, use_container_width=True, config={"displayModeBar": False})
        
        # --- PLOT 2: APPARENT RESISTIVITY PSEUDOSECTION ---
        st.markdown("""
        <div class="chart-title">Apparent Resistivity Pseudosection</div>
        <div class="chart-subtitle">Calculated apparent resistivity values plotted at median depths of investigation</div>
        """, unsafe_allow_html=True)
        
        # Interpolate scattered (X_mid, Z_pseudo) values onto regular grid for smooth contour rendering
        points = np.column_stack((x_mids, z_pseudos))
        grid_X, grid_Z = np.meshgrid(cell_x, cell_z)
        
        # Run griddata interpolation
        grid_vals = griddata(points, rho_calc_2d, (grid_X, grid_Z), method='linear')
        grid_vals_nearest = griddata(points, rho_calc_2d, (grid_X, grid_Z), method='nearest')
        grid_vals[np.isnan(grid_vals)] = grid_vals_nearest[np.isnan(grid_vals)]
        
        log_grid_vals = np.log10(grid_vals)
        
        fig_pseudo = go.Figure()
        
        # Pseudosection contour plot
        fig_pseudo.add_trace(go.Heatmap(
            x=cell_x,
            y=cell_z,
            z=log_grid_vals,
            colorscale='RdBu_r',
            zmin=1.0, zmax=4.0,
            hoverongaps=False,
            colorbar=dict(
                title=dict(text="Apparent ρa [Ωm]", font=dict(size=10)),
                tickvals=[1, 2, 3, 4],
                ticktext=["10", "100", "1000", "10000"],
                thickness=15,
                len=0.8
            )
        ))
        
        # Overlay measurement points
        fig_pseudo.add_trace(go.Scatter(
            x=x_mids,
            y=z_pseudos,
            mode='markers',
            name='Data Points',
            marker=dict(size=4, color='rgba(0,0,0,0.5)' if not IS_DARK else 'rgba(255,255,255,0.4)', symbol='circle'),
            showlegend=False
        ))
        
        layout_pseudo = dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans, sans-serif", color="#71717a" if not IS_DARK else "#a1a1aa", size=10),
            margin=dict(l=40, r=10, t=10, b=40),
            xaxis=dict(
                title=dict(text="Horizontal Spacing [meters]", font=dict(size=11)),
                gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                tickfont=dict(size=9),
            ),
            yaxis=dict(
                autorange='reversed',
                title=dict(text="Pseudo-depth [m]", font=dict(size=11)),
                gridcolor="rgba(0,0,0,0.05)" if not IS_DARK else "rgba(255,255,255,0.05)",
                tickfont=dict(size=9),
            ),
            height=300
        )
        fig_pseudo.update_layout(layout_pseudo)
        st.plotly_chart(fig_pseudo, use_container_width=True, config={"displayModeBar": False})
        
        # Export capabilities
        st.markdown("")
        df_export_2d = pd.DataFrame({
            "Midpoint_X_m": x_mids,
            "PseudoDepth_Z_m": z_pseudos,
            "Apparent_Resistivity_OhmM": rho_calc_2d
        })
        csv_2d = df_export_2d.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="💾 Export 2D Pseudosection Data (CSV)",
            data=csv_2d,
            file_name="simulated_2d_ert_data.csv",
            mime="text/csv",
            use_container_width=True
        )
