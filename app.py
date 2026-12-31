"""Telecom churn calculator. Run from the project root with streamlit run app.py."""
from decimal import Decimal
from math import isfinite
from pathlib import Path
import warnings

import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "best_model.pkl"
DIGEST = "c9e165004b3088530b1f763bd5826bf51f2dc6ab0079cd172dabfffadb788da1"

# Historical inputs only. Every displayed prediction comes from the pipeline.
CASES = (("Month-to-month", 6, 79.05), ("One year", 22, 100.05), ("Two year", 70, 77.30))
ADVICE = {
    "High": ("Up to 10%", "Call first",
             "Ask about recent service problems and affordability. Review a smaller plan "
             "before considering a discount."),
    "Medium": ("Up to 5%", "Check in",
               "Ask whether the plan still fits. Resolve billing or service issues first. "
               "Consider an offer only if price is a concern."),
    "Low": ("No discount", "Continue regular support",
            "Keep the current plan and respond to service requests. Skip a proactive offer."),
}

st.set_page_config(page_title="Churn Risk Calculator", layout="wide", page_icon=":material/cell_tower:")
st.html(ROOT / "app" / "style.css")
st.html("""
<div class="brand"><span class="signal" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
Telecom &nbsp; / &nbsp; Retention desk</div>
<h1 class="page-title">Churn Risk Calculator</h1>
<p class="intro">Estimate the likelihood of a customer leaving and decide who to contact first.</p>
""")


@st.cache_resource(show_spinner=False)
def verified_model(path, digest, revision):
    """Cache only the verified pipeline. A file change invalidates this entry."""
    from sklearn.exceptions import InconsistentVersionWarning
    from churn_inference import load_model

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return load_model(path, digest)


def show_model_error(message):
    st.error(message)
    st.stop()


try:
    from churn_inference import CONTRACTS, score_customer

    info = MODEL.stat()
    model = verified_model(MODEL, DIGEST, (info.st_mtime_ns, info.st_ctime_ns, info.st_size))
except FileNotFoundError:
    show_model_error("Model missing. Restore models/best_model.pkl from the reviewed ML release.")
except ModuleNotFoundError as error:
    if error.name == "churn_inference":
        show_model_error("Inference helper missing. Use a checkout that includes the reviewed ML files.")
    show_model_error("Missing software. Install the packages in requirements.txt with Python 3.12.")
except ValueError:
    show_model_error("Model verification failed. Check the checksum, input fields and class labels.")
except Exception:
    show_model_error("Cannot load the model. Check the release files and pinned package versions.")

cutoff = float(model.named_steps["classifier"].threshold)


def fill_inputs(case):
    st.session_state.contract, st.session_state.tenure, st.session_state.bill = case


def show_scale(probability=None):
    """Position a pointer using the raw score, independent of the rounded display."""
    marker = ""
    if probability is not None:
        marker = f'<i class="pointer" style="left:{probability:.8%}"></i>'
    st.html(f"""
    <div class="scale" aria-hidden="true">
      <div class="track" style="--cut:{cutoff:.8%}">{marker}</div>
      <div class="ticks"><span>0%</span><span style="left:{cutoff:.8%}">{cutoff:.2%}</span>
        <span style="left:60%">60%</span><span>100%</span></div>
    </div>
    """)


def assessment(contract, months, bill):
    if bill is None or not isfinite(bill) or not 18.25 <= bill <= 118.75:
        st.error("Enter monthly charges from 18.25 to 118.75 in sample units.")
        return
    if Decimal(str(bill)).as_tuple().exponent < -2:
        st.error("Use at most two decimal places for monthly charges.")
        return
    try:
        result = score_customer(model, contract, months, bill)
        band = result["risk"]
        offer, action, advice = ADVICE[band]
    except ValueError:
        st.error("Check the contract, whole months of service and monthly charges, then try again.")
        return
    except Exception:
        st.error("Prediction unavailable. Check the model and package versions before retrying.")
        return

    probability = result["probability"]
    st.html(f"""
    <div class="score" role="status">
      <strong>{probability:.2%}</strong><span class="pill {band}">{band} risk</span>
    </div>
    """)
    show_scale(probability)
    st.caption(f"Scored plan · {contract} · {months} months · {bill:.2f} per month")
    st.html(f"""
    <div class="action">
      <div class="offer"><span>Suggested discount</span><strong>{offer}</strong></div>
      <h3>{action}</h3><p>{advice}</p>
    </div>
    """)


# A nullable widget keeps a cleared field empty instead of restoring its default.
if "bill" not in st.session_state:
    st.session_state.bill = CASES[0][2]

left, right = st.columns([1, 1.08], gap="medium")
with left, st.container(key="details"):
    st.subheader("Customer details", anchor=False)
    with st.form("customer", border=False):
        contract = st.selectbox("Contract type", CONTRACTS, key="contract")
        months = st.slider("Customer tenure (months)", 0, 72, CASES[0][1], key="tenure")
        bill = st.number_input("Monthly charges", value=None, step=0.01,
                               format="%.2f", key="bill", placeholder="Enter monthly charges")
        st.caption("18.25 – 118.75 in the original sample units")
        with st.container(horizontal=True):
            submitted = st.form_submit_button("Predict churn", type="primary", width="stretch")
            st.form_submit_button("Reset", on_click=fill_inputs, args=(CASES[0],))

with right, st.container(key="assessment"):
    st.subheader("Churn probability", anchor=False)
    if submitted:
        assessment(contract, months, bill)
    else:
        st.html('<p class="guide">Select <b>Predict churn</b> to see a score and a suggested action.</p>')
        show_scale()
        st.html(f"""
        <div class="bands">
          <div><span class="pill Low">Low</span>Below {cutoff:.2%} · Routine support</div>
          <div><span class="pill Medium">Medium</span>From {cutoff:.2%} to under 60% · Check in</div>
          <div><span class="pill High">High</span>60% or above · Call first</div>
        </div>
        """)
    st.caption("Offers require agent review. No discount is applied automatically.")

with st.expander("Try a historical case"):
    st.write("Load a held-out plan, then select **Predict churn**. Reset restores the first plan.")
    with st.container(horizontal=True):
        for case in CASES:
            st.button(f"{case[0]} · {case[1]} months", on_click=fill_inputs, args=(case,))

with st.expander("How to interpret the score"):
    st.write(
        f"The model estimates churn from three plan details in the IBM Telco sample. "
        f"The contact threshold is about {cutoff:.2%}. Decisions use the full score before rounding. "
        "The 60% boundary and discount limits are pilot policies. "
        "The model cannot predict the effect of a discount or tell when someone will leave."
    )
    st.write("Use sample values only. The calculator keeps no customer history.")
