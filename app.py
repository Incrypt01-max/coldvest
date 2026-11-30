"""COLDVEST: own a slice of a solar cold room. Team XNERGIA, 10Alytics Global Hackathon 2026 (Finance)."""
import json, time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import joblib
import coldvest as cv

st.set_page_config(page_title="COLDVEST | Team XNERGIA", page_icon="🍅", layout="wide")
pio.templates.default = "plotly_dark"
OR, BL, GR, RD, YE = "#F07010", "#1890D0", "#40A818", "#E5484D", "#FFD34D"
TEAM = "Igbinosa Nosa Delight · Udomeh Ebinum Gerald · Olajide Komolafe"

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Bebas+Neue&display=swap');
.block-container{padding-top:1.4rem}
@keyframes slam{0%{transform:scale(2.2);opacity:0}70%{transform:scale(.95)}100%{transform:scale(1);opacity:1}}
@keyframes rise{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes fill{from{width:0}}
.hero{display:grid;grid-template-columns:1.25fr 1fr;border:4px solid #111;box-shadow:10px 10px 0 #F07010;background:#111;overflow:hidden}
.hero .a{padding:26px 30px;background:radial-gradient(circle,#ffffff12 1.5px,transparent 1.6px) 0 0/16px 16px,#111}
.hero .b{padding:26px 30px;background:#F07010;color:#111}
.hero h1{font-family:Anton,Impact,sans-serif;font-size:76px;line-height:.95;margin:0;color:#fff;animation:slam .6s cubic-bezier(.2,1.4,.4,1) both}.hero h1 span{color:#1890D0}
.hero p{font-size:18px;color:#ddd;margin:.6rem 0 0}.hero .b p{color:#111}
.big{font-family:Anton,Impact,sans-serif;font-size:54px;line-height:1}
.kick{font-family:'Bebas Neue',sans-serif;letter-spacing:.18em;font-size:18px;color:#FFD34D}
.card{border:3px solid #111;background:#181818;box-shadow:7px 7px 0 #1890D0;padding:18px 20px;animation:rise .5s both}
.card.o{box-shadow:7px 7px 0 #F07010}.card.g{box-shadow:7px 7px 0 #40A818}
.bar{height:16px;background:#2a2a2a;border-radius:8px;overflow:hidden}.bar i{display:block;height:100%;background:#40A818;animation:fill 1.2s ease both}
.poster{font-family:Anton,Impact,sans-serif;font-size:34px;line-height:1.05;color:#fff}
.steps{display:flex;gap:10px;margin:4px 0 14px;flex-wrap:wrap}.steps div{flex:1;min-width:150px;border:3px solid #111;background:#1b1b1b;padding:10px 12px;font-family:'Bebas Neue',sans-serif;font-size:20px;letter-spacing:.08em;animation:rise .5s both}
.steps b{display:inline-block;width:28px;height:28px;border-radius:50%;background:#F07010;color:#111;text-align:center;margin-right:8px}
.steps div:nth-child(2){animation-delay:.1s}.steps div:nth-child(3){animation-delay:.2s}.steps div:nth-child(4){animation-delay:.3s}
.phone{width:250px;margin:auto;background:#222;border-radius:34px;padding:22px 16px;border:3px solid #444;box-shadow:8px 8px 0 #F07010}
.phone .spk{width:60px;height:6px;border-radius:3px;background:#444;margin:0 auto 12px}
.phone .scr{background:#c7d6a8;color:#1a2a10;font-family:'Courier New',monospace;font-size:15px;line-height:1.35;padding:12px;height:170px;border-radius:6px;animation:rise .3s both}
.phone .ussd{font-size:11px;opacity:.7;margin-bottom:4px}
.phone .keys{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-top:14px}.phone .keys span{background:#333;color:#ddd;border-radius:10px;text-align:center;padding:6px 0;font-weight:700}
div[data-testid="stMetricValue"]{font-family:Anton,Impact,sans-serif;color:#F07010}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    return json.load(open(cv.RESULTS / "metrics.json")), pd.read_csv(cv.PROC / "loans_scored.csv")


@st.cache_resource
def model():
    try:
        return joblib.load(cv.MODELS / "coldvest_thinfile.joblib")
    except Exception:
        d = cv.load(); return cv.pipe(cv.THIN_NUM, cv.THIN_CAT, M["best_thin"]["model"]).fit(d[cv.THIN_NUM + cv.THIN_CAT], d["default"])


@st.cache_data
def sim(fee, util_mean, cost, n=1500):
    a = util_mean * 10; b = (1 - util_mean) * 10
    return cv.simulate_investor(n=n, fee_mean=fee, util_a=a, util_b=b, cost_usd=cost)


@st.cache_data(show_spinner="Running futures...")
def port(rooms, reserve, rule="measured", kg=1.5):
    return cv.simulate_portfolio(n=1200, rooms=rooms, reserve=reserve, fee_rule=rule, kg_mean=kg)


M, D = load(); MOD = model()
FF = M["fair_fee"]; INV = M["investor_scored"]; RF = M["room_fair"]; TB = cv.TBILL; FX = cv.FX
naira = lambda v: f"₦{v:,.0f}"
SHD = {r["name"]: r for r in M["shield"]}; FULL = SHD["Full Shield: 3 rooms + 15% first-loss"]

st.markdown(f"""<div class="hero"><div class="a"><div class="kick">10Alytics Global Hackathon 2026 · Finance track · SDG 12.3</div>
<h1>COLD<span>VEST</span></h1>
<p>Own a slice of a solar cold room at a Nigerian market, from ₦50,000. Traders store tomatoes for a fair fee; investors earn a return; food stops rotting.</p>
<p style="font-size:14px;color:#999">Team XNERGIA · {TEAM}</p></div>
<div class="b"><div class="kick" style="color:#111">With the ColdVest Shield, in 4,000 simulated futures</div>
<div class="big">{FULL['prob_beats_tbill']:.0%} beat T-bills</div><p>median {FULL['irr_p50']:.0%} a year (capped), bad case {FULL['irr_p10']:.0%}, vs {TB:.1%} on Treasury bills. The trader keeps 75% of the value saved in every future.</p>
<div class="big" style="margin-top:10px">{RF['kg_saved_per_year'] / 1000:.0f} tonnes</div><p>of food saved per room, per year.</p></div></div>""", unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["💸 Invest", "🛡️ Shield", "📡 Room live", "📱 Trader phone", "⚖️ Fair fee", "🔮 4,000 futures", "🧺 Credit check", "🍅 Impact", "🎬 Story and film"])

# ---------------- INVEST ----------------
ROOMS = pd.DataFrame([["Mile 12, Lagos", 6.605, 3.398, "Pilot", "tomatoes, peppers"], ["Oyingbo, Lagos", 6.480, 3.385, "Planned", "tomatoes, leafy greens"],
                      ["Bodija, Ibadan", 7.420, 3.910, "Planned", "tomatoes, fruit"], ["Ogbete, Enugu", 6.443, 7.493, "Planned", "tomatoes, fish"],
                      ["Dawanau, Kano", 12.080, 8.470, "Planned", "onions, tomatoes"]], columns=["room", "lat", "lon", "status", "produce"])
with tabs[0]:
    st.markdown("""<div class="steps"><div><b>1</b> Pick rooms</div><div><b>2</b> Choose your slice</div><div><b>3</b> Shield protects it</div><div><b>4</b> Get paid, see food saved</div></div>""", unsafe_allow_html=True)
    l, r = st.columns([1, 1.25])
    with l:
        picks = st.multiselect("Spread your slice across rooms", ROOMS["room"].tolist(), default=["Mile 12, Lagos", "Bodija, Ibadan", "Ogbete, Enugu"])
        k = max(1, len(picks))
        amt = st.select_slider("Your slice", options=[50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000], value=50_000, format_func=naira)
        shield = st.toggle("ColdVest Shield (first-loss partner covers 15%)", value=True)
        yrs = st.slider("Hold for (years)", 1, 7, 7)
        mp = ROOMS.copy(); mp["picked"] = mp["room"].isin(picks).map({True: "your rooms", False: "other rooms"})
        fm = px.scatter_map(mp, lat="lat", lon="lon", color="picked", hover_name="room", hover_data={"status": True, "produce": True, "lat": False, "lon": False, "picked": False},
                            color_discrete_map={"your rooms": OR, "other rooms": "#777"}, zoom=4.6, center=dict(lat=8.6, lon=5.6), height=300, map_style="carto-darkmatter")
        fm.update_traces(marker=dict(size=16)); fm.update_layout(margin=dict(t=0, b=0, l=0, r=0), legend=dict(orientation="h", y=0.02, x=0.02, bgcolor="rgba(0,0,0,.5)"))
        st.plotly_chart(fm, width="stretch")
    with r:
        P = port(min(k, 5), 0.15 if shield else 0.0)
        s_ = np.array(P["samples"])
        def grow(rate, y): return amt * (1 + rate) ** y
        p10, p50, p90 = (np.nanpercentile(s_, q) for q in (10, 50, 90))
        x = list(range(0, yrs + 1))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x + x[::-1], y=[grow(p90, y) for y in x] + [grow(p10, y) for y in x[::-1]], fill="toself", fillcolor="rgba(240,112,16,.25)",
                                 line=dict(width=0), name="8 in 10 futures fall in here", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=[grow(p50, y) for y in x], line=dict(color=OR, width=4), name=f"ColdVest median {p50:.0%}"))
        fig.add_trace(go.Scatter(x=x, y=[grow(TB, y) for y in x], line=dict(color="#fff", width=2, dash="dash"), name=f"Treasury bills {TB:.1%}"))
        fig.update_layout(height=330, yaxis_title="value of your slice (₦)", xaxis_title="years", margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.14))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"""<div class="card {'g' if shield else 'o'}"><div class="kick">{k} room{'s' if k > 1 else ''} · {'Shield on' if shield else 'no Shield'}</div>
<div class="poster">BEATS T-BILLS IN {P['prob_beats_tbill']:.0%} OF FUTURES · LOSS IN {P['prob_loss']:.1%}</div></div>""", unsafe_allow_html=True)
    share = amt / (25000 * FX)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Median value after {yrs} yrs", naira(grow(p50, yrs)), f"{'+' if p50 > TB else '-'}{naira(abs(grow(p50, yrs) - grow(TB, yrs)))} vs T-bills")
    m2.metric("Bad case (1 in 10)", naira(grow(p10, yrs)))
    m3.metric("Food your slice saves / yr", f"{RF['kg_saved_per_year'] * share:,.0f} kg")
    m4.metric("Traders keep, every future", "75%")
    st.caption("Mile 12 is the proposed pilot; other rooms are planned and illustrative. Each room's use, food saved and tomato price share a market-wide shock (correlation 0.35). "
               "With the Shield, investors are paid first up to a 30% a year cap. Simulations, not a promise; capital is at risk. A real offer would run through an SEC Nigeria registered crowdfunding portal.")

# ---------------- SHIELD ----------------
with tabs[1]:
    st.subheader("The ColdVest Shield: three layers that make the model hard to break")
    st.markdown("Stress-testing our own design exposed a hidden flaw: with a flat ₦450 fee, when harvests are poor or prices fall, **the trader keeps less than 54% in 1 future in 10, and in the worst futures pays more than storage saves her**. The Shield fixes that, then protects investors from the new risk.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("""<div class="card g"><div class="kick">Layer 1 · Proof-of-Freshness fee</div><div class="poster">FEE = 25% OF FOOD ACTUALLY SAVED</div><p style="color:#bbb">Crates are weighed in and out. The trader pays only on measured value, so she keeps 75% in every future, good or bad.</p></div>""", unsafe_allow_html=True)
    c2.markdown("""<div class="card"><div class="kick">Layer 2 · Slices across markets</div><div class="poster">ONE SLICE, THREE ROOMS</div><p style="color:#bbb">Each ₦50,000 is spread across rooms in different cities, so one bad market cannot sink it.</p></div>""", unsafe_allow_html=True)
    c3.markdown("""<div class="card o"><div class="kick">Layer 3 · First-loss partner</div><div class="poster">15% FROM A GRANT OR OPERATOR</div><p style="color:#bbb">Blended finance: the partner absorbs shortfalls first; investors are paid first, up to 30% a year.</p></div>""", unsafe_allow_html=True)
    st.write("")
    a1, a2, a3, a4 = st.columns(4)
    rule = a1.radio("Fee rule", ["Proof-of-Freshness", "Flat ₦450"], horizontal=False)
    nr = a2.select_slider("Rooms per slice", [1, 2, 3, 4, 5], value=3)
    res = a3.select_slider("First-loss partner", [0.0, 0.10, 0.15, 0.20], value=0.15, format_func=lambda v: f"{v:.0%}")
    kgm = a4.select_slider("Food saved per crate-day (kg)", [0.75, 1.0, 1.25, 1.5, 1.75, 2.0], value=1.5)
    S = port(nr, res, "measured" if rule.startswith("Proof") else "fixed", kgm)
    B0 = port(1, 0.0, "fixed", 1.5)
    h = go.Figure()
    h.add_trace(go.Histogram(x=np.clip(B0["samples"], -0.3, 0.8) * 100, name="before: flat fee, 1 room", marker_color="#666", opacity=.6, nbinsx=45))
    h.add_trace(go.Histogram(x=np.clip(S["samples"], -0.3, 0.8) * 100, name="your design", marker_color=OR, opacity=.8, nbinsx=45))
    h.add_vline(x=TB * 100, line=dict(color="#fff", dash="dash", width=2), annotation_text="T-bills")
    if res > 0: h.add_annotation(x=30, y=1, yref="paper", text="investor cap: 30%", showarrow=False, font=dict(color=OR), yanchor="bottom")
    h.update_layout(barmode="overlay", height=330, xaxis_title="investor return per year (%)", yaxis_title="futures", margin=dict(t=20, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(h, width="stretch")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Median return", f"{S['irr_p50']:.1%}", f"{(S['irr_p50'] - B0['irr_p50']) * 100:+.1f} pts")
    m2.metric("Bad case (1 in 10)", f"{S['irr_p10']:.1%}", f"{(S['irr_p10'] - B0['irr_p10']) * 100:+.1f} pts")
    m3.metric("Beats T-bills", f"{S['prob_beats_tbill']:.0%}")
    m4.metric("Loses money", f"{S['prob_loss']:.1%}")
    m5.metric("Trader keeps, worst 1 in 10", f"{S['trader_keeps_p10']:.0%}", "protected" if S['trader_keeps_p10'] >= .749 else "at risk", delta_color="normal" if S['trader_keeps_p10'] >= .749 else "inverse")
    st.dataframe(pd.DataFrame(M["shield"])[["name", "irr_p10", "irr_p50", "prob_beats_tbill", "prob_loss", "trader_keeps_p10"]].rename(columns={
        "name": "Design (4,000 futures)", "irr_p10": "Bad case", "irr_p50": "Median", "prob_beats_tbill": "Beats T-bills", "prob_loss": "Loses money", "trader_keeps_p10": "Trader keeps (worst 1 in 10)"}).style.format(
        {"Bad case": "{:.1%}", "Median": "{:.1%}", "Beats T-bills": "{:.0%}", "Loses money": "{:.1%}", "Trader keeps (worst 1 in 10)": "{:.0%}"}), hide_index=True, width="stretch")
    st.caption("Food saved per crate-day varies around its mean (lognormal, sd 0.35), tomato price around ₦1,200 per kg (sd 20%), room use around 70%, room cost ±30%. Honest limit: if only 1.0 kg is saved, even the full Shield beats T-bills in only about half of futures.")

# ---------------- ROOM LIVE ----------------
with tabs[2]:
    st.subheader("Mile 12 room, live")
    st.caption("Demo feed. In the pilot this comes from the room's temperature sensor, solar controller and the crate scale at the door.")
    @st.fragment(run_every=3)
    def live():
        t = time.time(); rng = np.random.default_rng(int(t // 3))
        hrs = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=48, freq="h")
        temp = 6 + 0.8 * np.sin(np.arange(48) / 24 * 2 * np.pi) + rng.normal(0, .25, 48)
        solar = np.clip(np.sin((hrs.hour.values - 6) / 12 * np.pi), 0, None) * 4.2
        batt = np.clip(55 + np.cumsum(solar - 1.6) * 1.2, 20, 100)
        crates = 104 + int((t // 3) % 9); kg_today = 41 * 1.5 * (pd.Timestamp.now().hour + pd.Timestamp.now().minute / 60) / 24 * 150 * .7 / 41
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Crates inside", f"{crates} / 150", f"{crates / 150:.0%} full")
        k2.metric("Room temperature", f"{temp[-1]:.1f} °C", "in range 4 to 8 °C")
        k3.metric("Battery", f"{batt[-1]:.0f}%", "solar charging" if solar[-1] > 0 else "night")
        k4.metric("Food saved today", f"{kg_today:,.0f} kg")
        k5.metric("Uptime, 30 days", "99.4%")
        g = go.Figure()
        g.add_trace(go.Scatter(x=hrs, y=temp, name="room °C", line=dict(color=BL, width=3)))
        g.add_trace(go.Bar(x=hrs, y=solar, name="solar kW", marker_color=YE, opacity=.5, yaxis="y2"))
        g.add_hrect(y0=4, y1=8, fillcolor="rgba(64,168,24,.12)", line_width=0)
        g.update_layout(height=300, margin=dict(t=10, b=10), yaxis=dict(title="°C", range=[0, 12]), yaxis2=dict(title="kW", overlaying="y", side="right", range=[0, 9]), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(g, width="stretch")
    live()
    st.markdown("**Proof-of-Freshness ledger** (each crate is weighed in and out; the fee is 25% of the value saved)")
    names = ["Iya Basira", "Mama Chika", "Alhaji Musa", "Bisi O.", "Iya Kemi", "Ngozi A."]
    rng = np.random.default_rng(4); rows = []
    for i in range(8):
        days = int(rng.integers(3, 15)); kg_in = 20.0; saved = round(min(kg_in * .9, 1.5 * days * rng.uniform(.7, 1.2)), 1); price = int(rng.choice([1000, 1100, 1200, 1300, 1400]))
        val = saved * price; rows.append([f"CR-{2041 + i}", names[i % 6], days, f"{saved} kg", naira(val), naira(val * .25), naira(val * .75), "pay at sale" if i % 3 else "paid"])
    st.dataframe(pd.DataFrame(rows, columns=["Crate", "Trader", "Days stored", "Food saved", "Value saved", "Fee (25%)", "Trader keeps (75%)", "Payment"]), hide_index=True, width="stretch")

# ---------------- TRADER PHONE ----------------
with tabs[3]:
    st.subheader("Traders don't need a smartphone")
    st.markdown("Most market traders use basic phones. ColdVest runs on a USSD code that works on any handset, with no data. Try it as Iya Basira.")
    ss = st.session_state
    ss.setdefault("ussd", "home"); ss.setdefault("crates", 0); ss.setdefault("owed", 0)
    SCREENS = {"home": "ColdVest Mile 12\n1. Store crates\n2. My crates\n3. Pay\n4. My credit",
               "store": "How many crates?\nFee: 25% of food saved\nCredit: pay at sale ✓",
               "stored": "{c} crates stored.\nPin: 4471\nWe will SMS you\nwhen you collect.",
               "mine": "Crates inside: {c}\nFood saved so far:\n{kg:.0f} kg (₦{v:,.0f})\nFee due at sale: ₦{f:,.0f}",
               "pay": "Fee due: ₦{f:,.0f}\n1. Pay from wallet\n2. Pay at sale",
               "paid": "Paid ₦{f:,.0f}. Thank you!\nYou kept ₦{k:,.0f}\nof food value.",
               "credit": "Credit limit: 10 crates\nRepaid on time: 6/6\nNext limit: 14 crates"}
    l, r = st.columns([1, 1.4])
    with l:
        kg = ss["crates"] * 1.5 * 4; v = kg * 1200; f = v * .25
        scr = SCREENS[ss["ussd"]].format(c=ss["crates"], kg=kg, v=v, f=f, k=v - f).replace("\n", "<br>")
        st.markdown(f"""<div class="phone"><div class="spk"></div><div class="scr"><div class="ussd">*347*50#</div>{scr}</div><div class="keys">{''.join(f'<span>{x}</span>' for x in '123456789*0#')}</div></div>""", unsafe_allow_html=True)
    with r:
        st.write("")
        if ss["ussd"] == "home":
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("1 · Store", width="stretch"): ss["ussd"] = "store"; st.rerun()
            if b2.button("2 · My crates", width="stretch"): ss["ussd"] = "mine"; st.rerun()
            if b3.button("3 · Pay", width="stretch"): ss["ussd"] = "pay"; st.rerun()
            if b4.button("4 · Credit", width="stretch"): ss["ussd"] = "credit"; st.rerun()
        elif ss["ussd"] == "store":
            n_ = st.number_input("Crates", 1, 10, 4)
            if st.button("Send", type="primary"): ss["crates"] = n_; ss["ussd"] = "stored"; st.rerun()
        elif ss["ussd"] == "pay":
            if st.button("1 · Pay from wallet", type="primary"): ss["ussd"] = "paid"; st.rerun()
            if st.button("2 · Pay at sale"): ss["ussd"] = "home"; st.rerun()
        if ss["ussd"] != "home" and st.button("0 · Back to menu"): ss["ussd"] = "home"; st.rerun()
        st.markdown("""<div class="card" style="margin-top:16px"><div class="kick">Why USSD</div><p style="color:#ccc;margin:0">Works on every network and handset, no data needed, and the trader sees the food value she keeps on every receipt. The same menu gives an SMS alert if the room temperature drifts.</p></div>""", unsafe_allow_html=True)

# ---------------- FUTURES ----------------
with tabs[5]:
    st.subheader("Stress the room: 1,500 futures, live")
    c1, c2, c3 = st.columns(3)
    fee = c1.slider("Fee per crate per day (₦)", 100, 600, 450, 50)
    util = c2.slider("Average share of crates in use", 0.40, 0.90, 0.70, 0.05)
    cost = c3.slider("Room cost (US$)", 16000, 40000, 25000, 1000)
    S = sim(fee, util, cost)
    a = np.array(S["samples"])
    h = go.Figure(go.Histogram(x=np.clip(a, -0.3, 1.0) * 100, nbinsx=50, marker_color=[OR], opacity=.9))
    h.add_vline(x=TB * 100, line=dict(color="#fff", dash="dash", width=3), annotation_text=f"T-bills {TB:.1%}", annotation_position="top")
    h.add_vline(x=S["irr_p50"] * 100, line=dict(color=GR, width=3), annotation_text=f"median {S['irr_p50']:.0%}", annotation_position="top right")
    h.update_layout(height=380, xaxis_title="investor return per year (%)", yaxis_title="futures", margin=dict(t=30, b=10), bargap=.05)
    st.plotly_chart(h, width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Median return / yr", f"{S['irr_p50']:.1%}")
    m2.metric("Bad case (10th pct)", f"{S['irr_p10']:.1%}")
    m3.metric("Beats Treasury bills", f"{S['prob_beats_tbill']:.0%}")
    m4.metric("Loses money", f"{S['prob_loss']:.1%}")
    st.caption("Each future draws utilisation (beta), fee (±₦30), room cost (±30%) and unpaid fees from traders who store on credit (half of crate-days; 21.6% default after credit scoring, half recovered).")

# ---------------- FAIR FEE ----------------
with tabs[4]:
    st.subheader("The problem our first model found, and the rule that fixed it")
    st.markdown(f"At today's market fee (about ₦200 per crate-day) investors earn a median **{M['investor_old_fee']['irr_p50']:.1%}**, far below Treasury bills. "
                f"Raise the fee too far and the trader loses. The **fair fee rule**: the trader always keeps at least **75%** of the food value storage saves her "
                f"({naira(FF['value_saved_per_crate_day'])} per crate-day), so the fee can be up to **{naira(FF['max_fair_fee'])}**.")
    fc = pd.DataFrame(M["fee_curve"])
    f = go.Figure()
    f.add_vrect(x0=80, x1=FF["max_fair_fee"], fillcolor="rgba(64,168,24,.15)", line_width=0, annotation_text="fair zone: trader keeps 75% or more", annotation_position="top left")
    f.add_trace(go.Scatter(x=fc["fee"], y=fc["irr_p50"] * 100, mode="lines+markers", line=dict(color=OR, width=4), name="investor median return"))
    f.add_trace(go.Scatter(x=fc["fee"], y=fc["trader_keeps"] * 100, mode="lines+markers", line=dict(color=GR, width=4), name="share of value the trader keeps", yaxis="y2"))
    f.add_hline(y=TB * 100, line=dict(color="#fff", dash="dash"), annotation_text="T-bills")
    f.update_layout(height=420, xaxis_title="fee per crate per day (₦)", yaxis=dict(title="investor return (%)"),
                    yaxis2=dict(title="trader keeps (%)", overlaying="y", side="right", range=[0, 100]), legend=dict(orientation="h", y=1.12), margin=dict(t=30))
    st.plotly_chart(f, width="stretch")
    pick = st.slider("Try a fee (₦)", 100, 600, 450, 50, key="ff")
    keep = 1 - pick / FF["value_saved_per_crate_day"]; S2 = sim(pick, .7, 25000)
    ok = keep >= FF["trader_share"] and S2["irr_p50"] > TB
    st.markdown(f"""<div class="card {'g' if ok else 'o'}"><div class="poster">FEE {naira(pick)} → TRADER KEEPS {keep:.0%} · INVESTOR {S2['irr_p50']:.0%} A YEAR</div>
<div style="color:#bbb;margin-top:6px">{'Both win. This is inside the fair zone and beats Treasury bills.' if ok else ('Trader keeps too little: outside the fair rule.' if keep < FF['trader_share'] else 'Fair to the trader, but investors would do better in Treasury bills.')}</div></div>""", unsafe_allow_html=True)
    st.caption("Assumes 1.5 kg saved per crate-day (shelf life rises from about 2 to 21 days) and tomatoes at ₦1,200 per kg (₦30,000 per 25 kg crate). Both are the riskiest numbers in the model and the first things the pilot measures.")

# ---------------- TRADER CHECK ----------------
with tabs[6]:
    st.subheader("Store now, pay at sale: who gets credit?")
    st.markdown("Most market traders have no bank history. Our credit model was trained on 1,000 real loans with every bank-balance, savings and bureau field **removed**, so it uses only what a thin-file trader can show.")
    c1, c2, c3 = st.columns(3)
    duration = c1.slider("Credit length (months)", 4, 72, 6)
    amount = c1.number_input("Credit amount (model units)", 250, 20000, 1500, 250)
    inst = c1.slider("Repayment as share of income (1 low to 4 high)", 1, 4, 2)
    age = c2.slider("Age", 18, 75, 41)
    emp = c2.selectbox("Years trading", ['... >= 7 years', '4 <= ... < 7 years', '1 <= ... < 4 years', '... < 1 year', 'unemployed'])
    housing = c2.selectbox("Housing", ['own', 'rent', 'for free'], index=1)
    purpose = c3.selectbox("Purpose", ['business', 'furniture/equipment', 'domestic appliances', 'repairs', 'education', 'others'])
    prop = c3.selectbox("Assets", ['real estate', 'car or other', 'building society savings agreement/life insurance', 'unknown/no property'], index=3)
    phone = c3.radio("Registered phone", ["yes", "no"], horizontal=True)
    row = D[cv.THIN_NUM + cv.THIN_CAT].mode().iloc[[0]].copy()
    row["amount"] = amount; row["duration"] = duration; row["installment_rate"] = inst; row["age"] = age
    row["employment_duration"] = emp; row["housing"] = housing; row["purpose"] = purpose; row["property"] = prop; row["telephone"] = phone
    p = float(MOD.predict_proba(row)[:, 1][0]); thr = float(np.quantile(D["p_default_thin_oof"], 0.7))
    yes = p <= thr
    st.markdown(f"""<div class="card {'g' if yes else 'o'}"><div class="kick">Credit model decision</div>
<div class="poster">{'✓ STORE NOW, PAY AT SALE' if yes else '✕ PAY AS YOU STORE (start small, build history)'}</div>
<div style="color:#bbb;margin-top:6px">Chance of not paying: {p:.0%} (cut-off {thr:.0%}, approving the safest 70%). Either way she can use the room.</div></div>""", unsafe_allow_html=True)
    ac = pd.DataFrame(M["approval_curve_thin"])
    g = px.bar(ac, x="approval_rate", y=["default_rate_approved", "default_rate_declined"], barmode="group", color_discrete_sequence=[GR, RD])
    g.update_layout(height=300, xaxis_tickformat=".0%", yaxis_tickformat=".0%", xaxis_title="share of traders given credit", yaxis_title="default rate", legend_title=None, margin=dict(t=10))
    st.plotly_chart(g, width="stretch")
    st.caption(f"Thin-file model ROC-AUC {M['best_thin']['auc']:.3f} (5x repeated 5-fold) vs {M['best_full']['auc']:.3f} with full bank data. Approving 70% cuts defaults from 30% to {M['inclusion']['default_rate_approved']:.1%}. Data: German credit (UCI), a stand-in until pilot repayment data exists.")

# ---------------- FOOD SAVED ----------------
with tabs[7]:
    st.subheader("What one room does for the market")
    rooms = st.slider("Rooms funded", 1, 50, 1)
    kg = RF["kg_saved_per_year"] * rooms
    st.markdown(f"""<div style="display:flex;gap:18px;flex-wrap:wrap">
<div class="card g" style="flex:1;min-width:220px"><div class="kick">Food saved / year</div><div class="big">{kg / 1000:,.0f} t</div><div style="color:#aaa">≈ {kg / 25:,.0f} crates of tomatoes</div></div>
<div class="card o" style="flex:1;min-width:220px"><div class="kick">Investors needed at ₦50k</div><div class="big">{rooms * 25000 * FX / 50000:,.0f}</div><div style="color:#aaa">or fewer, larger slices</div></div>
<div class="card" style="flex:1;min-width:220px"><div class="kick">Value kept by traders / year</div><div class="big">{naira(kg * 1200 * .75 / 1e6)}m</div><div style="color:#aaa">75% of food value saved</div></div></div>""", unsafe_allow_html=True)
    st.write("")
    econ = pd.DataFrame([{"": "Old fee (₦200)", **{k: M["room"][k] for k in ("revenue", "net", "yield", "payback_years")}},
                         {"": "Fair fee (₦450)", **{k: RF[k] for k in ("revenue", "net", "yield", "payback_years")}}])
    econ["revenue"] = econ["revenue"].map(naira); econ["net"] = econ["net"].map(naira); econ["yield"] = econ["yield"].map(lambda v: f"{v:.0%}"); econ["payback_years"] = econ["payback_years"].map(lambda v: f"{v:.1f}")
    st.dataframe(econ.rename(columns={"revenue": "Revenue / yr", "net": "Cash to investors / yr", "yield": "Simple yield", "payback_years": "Payback (years)"}), hide_index=True, width="stretch")
    st.caption("Room: 150 crates, 70% in use, 30% running costs. SDG 12.3: halve food loss along supply chains. Close to half of Nigeria's tomatoes are lost after harvest.")

# ---------------- STORY ----------------
with tabs[8]:
    a, b = st.columns([1.3, 1])
    try:
        a.video(str(next((p for p in (cv.ROOT / "assets" / "ColdVest_film.mp4", cv.ROOT / "ColdVest_XNERGIA_film.mp4") if p.exists()), cv.ROOT / "assets" / "ColdVest_film.mp4")))
    except Exception:
        a.info("Film: see the submission video.")
    b.markdown(f"""<div class="poster">TWO WOMEN WHO HAVE NEVER MET.</div>
<p style="font-size:18px"><b>Iya Basira</b> sells tomatoes at Mile 12. Without cold storage, 4 of her 10 crates rot by day three.
<b>Ada</b> is a nurse in London who wants her savings to do something real back home. With ColdVest, Ada owns a slice of the Mile 12 cold room,
Basira stores now and pays at sale, and her tomatoes stay fresh for up to three weeks.</p>
<p style="color:#999;font-size:14px">Basira and Ada are illustrative composites.</p>""", unsafe_allow_html=True)
    st.markdown(f"""
**Honest limits.** Returns are simulations from published cost and fee ranges, not pilot data. The two riskiest numbers are food saved per crate-day and
the tomato price; the Mile 12 pilot measures both first. Credit data is German (UCI), a stand-in. Any public offer needs an SEC Nigeria registered crowdfunding portal.

**Team XNERGIA.** {TEAM}
""")
