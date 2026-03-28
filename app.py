import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

from core.objects import SpaceObject
from core.physics import predict_trajectory, simulate_step, calculate_future_min_distance
from core.swarm import resolve_swarm_conflicts
from visualization.plot_3d import plot_objects

st.set_page_config(layout="wide", page_title="AI Satellite Digital Twin", page_icon="🛰️", initial_sidebar_state="expanded")

# --- CUSTOM CSS FOR PREMIUM LOOK ---
st.markdown("""
    <style>
    .big-font { font-size: 24px !important; font-weight: bold; }
    .metric-value { font-size: 32px; font-weight: 800; color: #00f0ff; }
    .stApp { background-color: #0b0f19; color: white; }
    div[data-testid="stSidebar"] { background-color: #111827 !important; border-right: 1px solid #1f2937; }
    .risk-high { background-color: rgba(255, 0, 0, 0.2); border: 1px solid red; padding: 10px; border-radius: 5px; color: #ff4d4d;}
    .risk-low { background-color: rgba(0, 255, 0, 0.1); border: 1px solid green; padding: 10px; border-radius: 5px; color: #4dff4d; }
    .stButton>button { background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%); color: black; font-weight: bold; border-radius: 8px; border: none; }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# INIT STATE & LOAD MODEL
# -----------------------------
@st.cache_resource
def load_ai_model():
    model_path = "models/collision_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_ai_model()

if "objects" not in st.session_state:
    st.session_state.objects = [
        SpaceObject("SAT-0", [70.0, 30.0, 10.0], [-2.0, 5.0, 1.0], mass=1000, fuel=500),
        SpaceObject("SAT-1", [-40.0, -10.0, 50.0], [5.0, -1.0, -2.0], mass=800, fuel=300),
        SpaceObject("DEBRIS-X", [20.0, 60.0, -20.0], [0.0, -6.0, 3.0], mass=50, fuel=0)
    ]

# -----------------------------
# SIDEBAR CONFIGURATION
# -----------------------------
st.sidebar.markdown("<div class='big-font'>🛰️ Mission Control</div>", unsafe_allow_html=True)
st.sidebar.write("Advanced AI-Powered Collison Avoidance & Swarm Management")
st.sidebar.divider()

if st.sidebar.button("⏱️ Advance Simulation (dt=0.5s)", use_container_width=True):
    simulate_step(st.session_state.objects, dt=0.5)
    st.rerun()

st.sidebar.subheader("Add Object")
with st.sidebar.form("add_obj_form"):
    obj_id = st.text_input("Name", "NEW-SAT")
    col1, col2, col3 = st.columns(3)
    x = col1.number_input("X", value=100.0)
    y = col2.number_input("Y", value=0.0)
    z = col3.number_input("Z", value=50.0)
    
    vx = col1.number_input("VX", value=-3.0)
    vy = col2.number_input("VY", value=2.0)
    vz = col3.number_input("VZ", value=0.0)
    
    submit = st.form_submit_button("Launch Orbit")
    if submit:
        st.session_state.objects.append(SpaceObject(obj_id, [x, y, z], [vx, vy, vz]))
        st.rerun()

if st.sidebar.button("Reset Simulation", use_container_width=True):
    del st.session_state["objects"]
    st.rerun()

# -----------------------------
# MAIN DASHBOARD CONTENT
# -----------------------------
st.title("🌐 AI Digital Twin & Swarm Network")
st.write("Real-time telemetry, historical paths, predicted trajectories, and AI collision assessment.")

colA, colB = st.columns([2, 1])

# --- PHYSICS & PREDICTIONS ---
trajectories = [predict_trajectory(obj, time_steps=60, dt=0.5) for obj in st.session_state.objects]
results = []
risk_predictions = []

for i in range(len(st.session_state.objects)):
    for j in range(i+1, len(st.session_state.objects)):
        objA = st.session_state.objects[i]
        objB = st.session_state.objects[j]

        # Calculate Physics
        min_dist, ttc = calculate_future_min_distance(objA, objB, time_steps=60, dt=0.5)
        rel_vel = np.linalg.norm(objA.velocity - objB.velocity)

        # AI Prediction
        prob = 0.0
        risk = "LOW"
        if model:
            # Angle approx logic for the feature requirement
            val = np.dot(objA.velocity, objB.velocity) / (np.linalg.norm(objA.velocity)*np.linalg.norm(objB.velocity))
            # clamp val to [-1, 1] to avoid nan in unideal floating point division
            val = max(-1.0, min(1.0, val))
            angle = np.degrees(np.arccos(val))

            features = pd.DataFrame({'distance': [min_dist], 'relative_velocity': [rel_vel], 'angle': [angle]})
            prob = model.predict_proba(features)[0][1] # Probability of collision (class 1)
            
            if prob > 0.7: risk = "HIGH"
            elif prob > 0.3: risk = "MEDIUM"
            else: risk = "LOW"
        else:
            if min_dist < 20: risk, prob = "HIGH", 0.9
            elif min_dist < 50: risk, prob = "MEDIUM", 0.5
            else: risk, prob = "LOW", 0.1

        res_dict = {
            'obj1': objA.id, 'obj2': objB.id,
            'min_dist': min_dist, 'ttc': ttc, 'rel_vel': round(rel_vel, 2),
            'probability': prob, 'risk_level': risk
        }
        risk_predictions.append(res_dict)
        results.append([objA.id, objB.id, min_dist, ttc, round(prob*100, 1), risk])

# --- SWARM INTELLIGENCE ---
maneuvers = resolve_swarm_conflicts(st.session_state.objects, risk_predictions)

# --- RENDERING ---
with colA:
    st.subheader("🛰️ 3D Digital Twin Trajectory View")
    fig = plot_objects(st.session_state.objects, trajectories)
    st.plotly_chart(fig, use_container_width=True)

with colB:
    st.subheader("⚠️ AI Collision Risk Analysis")
    if not model:
        st.warning("AI Model not found! Falling back to heuristic risk scores. (Run train_model.py)")

    for res in risk_predictions:
        if res['risk_level'] == 'HIGH':
            st.markdown(f"""
            <div class='risk-high'>
                <strong>🔴 CRITICAL ALERT: {res['obj1']} & {res['obj2']}</strong><br/>
                Probability: {res['probability']*100:.1f}%<br/>
                Min Dist: {res['min_dist']} km (TTC: {res['ttc']}s)
            </div><br/>
            """, unsafe_allow_html=True)
        elif res['risk_level'] == 'MEDIUM':
            st.warning(f"🟡 WARNING: {res['obj1']} & {res['obj2']} - {res['probability']*100:.1f}% Risk")
            
    if all(r['risk_level'] == 'LOW' for r in risk_predictions):
        st.markdown("<div class='risk-low'>✅ All objects are in safe operational orbits.</div>", unsafe_allow_html=True)

    st.subheader("🚀 Swarm Intelligence Orders")
    if maneuvers:
        for obj_id, dv in maneuvers.items():
            obj = next(o for o in st.session_state.objects if o.id == obj_id)
            if obj.fuel > 0:
                cost = round(obj.mass * (1 - np.exp(-np.linalg.norm(dv) / 20.0)), 2)
                st.info(f"**{obj_id}**: Evasive Maneuver Required.\n\nΔv: [{dv[0]:.1f}, {dv[1]:.1f}, {dv[2]:.1f}] m/s\n\nEstimated Fuel Cost: {cost} kg")
            else:
                st.error(f"**{obj_id}**: Evasive Maneuver Required, but NO FUEL REMAINING!")
    else:
        st.success("No maneuvers required. Trajectories optimized.")

st.divider()

st.subheader("📡 Comprehensive Telemetry Logs")
if results:
    df = pd.DataFrame(results, columns=["Object A", "Object B", "Min Distance (km)", "Time to Closest (s)", "Collision Prob (%)", "Risk Level"])
    
    def highlight_risk(val):
        if val == "HIGH": return "background-color: #ff4d4d; color: white; font-weight: bold"
        elif val == "MEDIUM": return "background-color: #ffcc00; color: black; font-weight: bold"
        return "background-color: #00cc66; color: white"
        
    st.dataframe(df.style.applymap(highlight_risk, subset=["Risk Level"]), use_container_width=True)
else:
    st.write("Not enough objects for collision analysis.")