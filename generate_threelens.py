"""
Synthetic THREE-LENS banking data generator aligned with the Outlier Flow Detection Blueprint.
All data is synthetic. Generates unified-key records across Glassbox, AppDynamics EUM, Splunk,
existing vendor verdicts, customer baselines, and audit labels covering:

  - All 6 blueprint threat patterns:
      1. account_takeover (ato_in_app, ato_scripted_payment)
      2. scam (scam_app: genuine device, coaching/tab-blur, hesitation, pasted payee, dismissed warnings)
      3. bots (bot_credential_stuffing)
      4. session_hijack (mid-session device/IP/geo switch)
      5. money_mule (mule_money_in_out + shared mule payees)
      6. scripted_api_abuse (server actions with no screen / no EUM)
  - All 5 blueprint decision points:
      signin, contact_change, payee_add, payment (zelle/wire/billpay/internal), limit_change
  - Pilot journey focus: add_payee -> zelle / wire
  - Benign outliers & fairness cohorts:
      travel, new device, life-event large payments, accessibility users, authorized AI agents
"""
import os
import hashlib
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
START = pd.Timestamp("2026-10-01")
DAYS, N_CUST, N_NORMAL, LIMIT = 30, 3000, 15000, 2500
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"


def hx(n: int) -> str:
    return "".join(rng.choice(list("0123456789abcdef"), n))


def hash_key(raw: str) -> str:
    return "C-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def ip() -> str:
    return f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"


CARRIER = [ip() for _ in range(300)]
HOSTING = [ip() for _ in range(150)]
FOREIGN = [ip() for _ in range(300)]
CITIES = ["Charlotte", "Atlanta", "Dallas", "Chicago", "Denver", "Seattle", "Boston", "Miami"]
FCOUNTRY = ["RO", "NG", "VN", "RU", "BR", "PK"]
MODELS = [
    ("iPhone 15", "iOS 18", True, "mobile_app"),
    ("iPhone 14", "iOS 18", True, "mobile_app"),
    ("Pixel 8", "Android 14", True, "mobile_app"),
    ("Galaxy S24", "Android 14", True, "mobile_app"),
    ("Windows Chrome", "Windows 11", False, "web"),
    ("Mac Safari", "macOS 14", False, "web"),
]
APPV = ["9.4.1", "9.4.0", "9.3.2", "9.2.0"]


def mk_dev() -> dict:
    m = MODELS[rng.choice(len(MODELS), p=[.30, .18, .14, .16, .15, .07])]
    return dict(
        key="D-" + hx(10),
        model=m[0],
        os=m[1],
        app=str(rng.choice(APPV)) if m[2] else "web",
        channel=m[3],
    )


# ---------------- customers ----------------
BILLERS = [f"P-BILL{i:02d}" for i in range(20)]
JN = [
    "pay_known",
    "check_only",
    "statements",
    "bill_pay",
    "transfer",
    "add_payee_zelle",
    "add_payee_wire",
    "change_contact",
    "limit_change",
]
BASE_W = np.array([.28, .25, .10, .12, .07, .07, .04, .04, .03])
PEER_GROUPS = ["mobile_first", "bill_pay_heavy", "desktop_banker", "small_business"]

cust, prof = [], []
for i in range(N_CUST):
    devs = [mk_dev() for _ in range(rng.choice([1, 2], p=[.7, .3]))]
    peer = str(rng.choice(PEER_GROUPS, p=[.40, .25, .20, .15]))
    # Behavioral peer group distributions (never protected traits)
    typ_base = {"mobile_first": 4.9, "bill_pay_heavy": 5.6, "desktop_banker": 5.4, "small_business": 6.3}[peer]
    typ = float(np.exp(rng.normal(typ_base, .45)))
    tenure = int(rng.integers(5, 3000))  # includes thin-file new customers (<30d)
    is_access = bool(rng.random() < .04)
    has_agent = bool(rng.random() < .025)
    age_cohort = str(rng.choice(["18_34", "35_54", "55_plus"], p=[.30, .42, .28]))

    w_prior = BASE_W.copy()
    if peer == "small_business":
        w_prior[6] *= 2.5  # more wires
    elif peer == "bill_pay_heavy":
        w_prior[3] *= 2.2
    w_prior /= w_prior.sum()

    ck = hash_key(f"CUST-{i:06d}")
    c = dict(
        ck=ck,
        devs=devs,
        home_ip=ip(),
        city=CITIES[i % 8],
        saved=list(rng.choice(BILLERS, 2, replace=False)) + [f"P-{hx(8)}" for _ in range(rng.integers(2, 6))],
        typ=typ,
        hour=int(np.clip(rng.normal(14, 5), 5, 23)),
        peer=peer,
        w=rng.dirichlet(w_prior * 25),
        tenure=tenure,
        is_access=is_access,
        has_agent=has_agent,
        age_cohort=age_cohort,
    )
    cust.append(c)
    hist_n = max(1, int(rng.poisson(2 if tenure < 45 else 9)))
    hist = np.exp(rng.normal(np.log(typ), .4, hist_n))
    prof.append(
        dict(
            customer_key=c["ck"],
            peer_group=c["peer"],
            tenure_days=tenure,
            usual_device_key=devs[0]["key"],
            usual_country="US",
            usual_hour=c["hour"],
            payments_90d=len(hist),
            pay_mean_90d=round(float(hist.mean()), 2),
            pay_max_90d=round(float(hist.max()), 2),
            pay_std_90d=round(float(hist.std() + 1), 2),
            contact_changes_12m=int(rng.random() < .10),
            daily_limit=LIMIT * (2 if peer == "small_business" else 1),
        )
    )

# ---------------- row collectors ----------------
GB, EUM, SP, VEN, LAB = [], [], [], [], []
sid_n = [0]


def new_sid() -> str:
    sid_n[0] += 1
    return f"S-{sid_n[0]:07d}"


def ts(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def rand_time(h=None) -> pd.Timestamp:
    d = int(rng.integers(0, DAYS))
    hh = int(rng.integers(0, 24)) if h is None else int(np.clip(rng.normal(h, 3), 0, 23))
    return START + pd.Timedelta(days=d, hours=hh, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))


def step(
    screen,
    dwell,
    paste=0,
    typed=0,
    hes=0,
    warn=0,
    dismiss=0,
    tab_blur=0,
    re_edits=0,
    api=None,
    srv=None,
    gb=True,
    eum=True,
    scripted=False,
    override_ctx=None,
):
    return dict(
        screen=screen,
        dwell=dwell,
        paste=paste,
        typed=typed,
        hes=hes,
        warn=warn,
        dismiss=dismiss,
        tab_blur=tab_blur,
        re_edits=re_edits,
        api=api,
        srv=srv,
        gb=gb,
        eum=eum,
        scripted=scripted,
        override_ctx=override_ctx,
    )


def ln(m, s=0.45) -> float:
    return float(np.exp(rng.normal(np.log(max(m, 0.05)), s)))


DETECT = {
    "normal": (.004, .010, .006, .002, .006),
    "agent": (.15, .05, .03, .12, .02),
    "bot": (.80, .50, .30, .60, .05),
    "ato_scripted": (.10, .30, .40, .15, .35),
    "ato_inapp": (.05, .25, .35, .05, .40),
    "session_hijack": (.02, .10, .15, .02, .25),
    "scam": (.01, .05, .10, .01, .28),
    "mule": (.03, .05, .08, .02, .10),
}
VN = ["AKAMAI", "ARKOSE", "NUDATA", "SHAPE", "BIOCATCH"]
VR = {
    "AKAMAI": ["KNOWN_BOT_SIGNATURE", "HIGH_REQUEST_RATE", "IP_REPUTATION"],
    "ARKOSE": ["CHALLENGE_FAILED", "SUSPICIOUS_SOLVE_PATTERN"],
    "NUDATA": ["DEVICE_ANOMALY", "VELOCITY", "PROXY_DETECTED"],
    "SHAPE": ["AUTOMATION_DETECTED", "HEADLESS_BROWSER"],
    "BIOCATCH": ["NON_HUMAN_CADENCE", "REMOTE_ACCESS_SUSPECTED", "UNFAMILIAR_BEHAVIOR"],
}


def vendor_row(sid, ck, kind, ipaddr):
    r = dict(session_key=sid, customer_key=ck, ipv4_address=ipaddr)
    n = 0
    for name, p in zip(VN, DETECT[kind]):
        f = rng.random() < p
        n += f
        r[f"{name}_status"] = ("CHALLENGE" if name == "ARKOSE" else "FAIL") if f else "PASS"
        r[f"{name}_reason"] = str(rng.choice(VR[name])) if f else ""
    r["Akamai_Bot"] = "Y" if (r["AKAMAI_status"] == "FAIL" and kind in ("bot", "agent")) else "N"
    r["L_Akamai_EdgeScan"] = int(np.clip(rng.normal(75 if r["AKAMAI_status"] == "FAIL" else 10, 8), 0, 100))
    r["recommended_action"] = "DENY" if n >= 2 else ("CHALLENGE" if n == 1 else "ALLOW")
    VEN.append(r)


def emit(
    sid,
    c,
    dev,
    t0,
    steps,
    kind,
    ipaddr,
    country,
    city,
    net,
    ftype,
    fpattern,
    jtype,
    adblock=False,
    channel_override=None,
):
    t = t0
    fraud_val = 0.0
    for s in steps:
        t = t + pd.Timedelta(seconds=float(s["dwell"]))
        ctx = s.get("override_ctx")
        s_dev = ctx["dev"] if ctx else dev
        s_ip = ctx["ip"] if ctx else ipaddr
        s_country = ctx["country"] if ctx else country
        s_city = ctx["city"] if ctx else city
        s_net = ctx["net"] if ctx else net
        ch = channel_override or s_dev.get("channel", "mobile_app")

        gb_delay = int(ln(800, 0.5))
        eum_delay = int(ln(450, 0.4))
        sp_delay = int(ln(120, 0.3))

        if s["gb"] and not adblock:
            GB.append(
                dict(
                    session_key=sid,
                    customer_key=c["ck"],
                    device_key=s_dev["key"],
                    event_ts=ts(t),
                    screen=s["screen"],
                    n_paste_fields=s["paste"],
                    n_typed_fields=s["typed"],
                    dwell_ms=int(s["dwell"] * 1000),
                    hesitation_ms=int(s["hes"]),
                    warning_shown=s["warn"],
                    warning_dismissed=s["dismiss"],
                    tab_blur_count=s["tab_blur"],
                    re_edits=s["re_edits"],
                    channel=ch,
                    ingest_delay_ms=gb_delay,
                )
            )
        rk = "" if s["scripted"] else "R-" + hx(10)
        if s["api"] and s["eum"] and not s["scripted"] and rng.random() > 0.02:  # 2% EUM sampling loss
            EUM.append(
                dict(
                    session_key=sid,
                    request_key=rk,
                    customer_key=c["ck"],
                    device_key=s_dev["key"],
                    request_ts=ts(t + pd.Timedelta(milliseconds=250)),
                    endpoint=s["api"],
                    http_status=200,
                    latency_ms=int(ln(200, 0.4)),
                    device_model=s_dev["model"],
                    os=s_dev["os"],
                    app_version=s_dev["app"],
                    ip=s_ip,
                    country=s_country,
                    city=s_city,
                    network_type=s_net,
                    backend_txn_id="TX-" + hx(8),
                    channel=ch,
                    ingest_delay_ms=eum_delay,
                )
            )
        if s["srv"]:
            e = dict(
                event_ts=ts(t + pd.Timedelta(milliseconds=350)),
                session_key=sid,
                request_key=rk,
                customer_key=c["ck"],
                device_key=s_dev["key"],
                event_type="",
                amount="",
                payment_type="",
                payee_id="",
                outcome="success",
                ip=s_ip,
                auth_method="",
                channel=ch,
                limit_after="",
                ingest_delay_ms=sp_delay,
            )
            e.update(s["srv"])
            if e["event_type"] == "payment" and e["amount"] != "":
                fraud_val = max(fraud_val, float(e["amount"]))
            SP.append(e)

    is_fr = int(kind not in ("normal", "agent"))
    LAB.append(
        dict(
            session_key=sid,
            is_fraud=is_fr,
            fraud_type=ftype,
            fraud_pattern=fpattern,
            journey_type=jtype,
            fraud_value_usd=round(fraud_val if is_fr else 0.0, 2),
            age_cohort=c["age_cohort"],
            is_accessibility_user=int(c["is_access"]),
            is_authorized_agent=int(kind == "agent"),
        )
    )
    vendor_row(sid, c["ck"], kind, ipaddr)


def login(c, newdev, dwell=None, paste=0, fail=False, auth_override=None):
    slow = 1.9 if c["is_access"] else 1.0
    auth = auth_override or (
        "password_sms" if newdev else str(rng.choice(["face_id", "password"], p=[.7, .3]))
    )
    return step(
        "login",
        (dwell or ln(5)) * slow,
        typed=max(0, 2 - paste),
        paste=paste,
        hes=ln(1400, 0.5) if c["is_access"] else 0,
        api="/api/login",
        srv=dict(event_type="signin", outcome="failure" if fail else "success", auth_method=auth),
    )


def pay_amount(c, is_wire=False):
    lim = LIMIT * (2 if c["peer"] == "small_business" else 1)
    a = ln(c["typ"] * (1.8 if is_wire else 1.0), 0.35)
    if rng.random() < 0.05:
        a *= rng.uniform(2.5, 6.0)  # benign life-event large payment
    return round(min(a, lim), 2)


def normal_journey(c, j, newdev):
    slow = 2.0 if c["is_access"] else 1.0
    hes_base = ln(2400, 0.5) if c["is_access"] else ln(300, 0.5)
    re_ed = int(c["is_access"] and rng.random() < 0.35) + int(rng.random() < 0.08)

    S = [login(c, newdev)]
    skip_bal = rng.random() < 0.10
    bal = step("check_balance", ln(6) * slow, api="/api/balance")
    if j == "pay_known":
        if not skip_bal:
            S.append(bal)
        S += [
            step("zelle", ln(6) * slow, typed=1, hes=hes_base),
            step("select_saved_payee", ln(4) * slow, api="/api/payees"),
            step(
                "confirm",
                ln(5) * slow,
                hes=hes_base,
                api="/api/zelle/send",
                srv=dict(event_type="payment", amount=pay_amount(c), payment_type="zelle", payee_id=str(rng.choice(c["saved"]))),
            ),
        ]
    elif j == "check_only":
        S += [bal, step("logout", ln(3) * slow, api="/api/logout")]
    elif j == "statements":
        S += [bal, step("statements", ln(10) * slow, api="/api/statements"), step("logout", ln(3) * slow)]
    elif j == "bill_pay":
        S += [
            step("bill_pay", ln(5) * slow, api="/api/billpay"),
            step("select_saved_payee", ln(4) * slow, api="/api/payees"),
            step(
                "confirm",
                ln(5) * slow,
                api="/api/billpay/send",
                srv=dict(
                    event_type="payment",
                    amount=pay_amount(c),
                    payment_type="billpay",
                    payee_id=str(rng.choice(c["saved"][:2])),
                ),
            ),
        ]
    elif j == "transfer":
        S += [
            bal,
            step("transfer", ln(6) * slow, typed=1),
            step(
                "confirm",
                ln(5) * slow,
                api="/api/transfer",
                srv=dict(event_type="payment", amount=pay_amount(c), payment_type="internal", payee_id="P-SELF"),
            ),
        ]
    elif j in ("add_payee_zelle", "add_payee_wire"):
        is_wire = j == "add_payee_wire"
        pid = f"P-{hx(8)}"
        pasted = int(rng.random() < 0.35)
        hes = ln(2600, 0.5) if c["is_access"] else (ln(1400, 0.5) if rng.random() < 0.25 else ln(300, 0.5))
        amt = pay_amount(c, is_wire=is_wire)
        rail = "wire" if is_wire else "zelle"
        if not skip_bal:
            S.append(bal)
        S += [
            step(
                "add_payee",
                ln(15) * slow,
                paste=pasted,
                typed=2 - pasted,
                hes=hes,
                re_edits=re_ed,
                api="/api/payee/add",
                srv=dict(event_type="payee_add", payee_id=pid),
            ),
            step(rail, ln(6) * slow, typed=1, hes=hes),
            step(
                "confirm",
                ln(7) * slow,
                hes=hes,
                warn=(w := int(rng.random() < 0.18)),
                dismiss=int(w and rng.random() < 0.35),
                api=f"/api/{rail}/send",
                srv=dict(event_type="payment", amount=amt, payment_type=rail, payee_id=pid),
            ),
        ]
        c["saved"].append(pid)
    elif j == "change_contact":
        S += [
            step("profile", ln(5) * slow, api="/api/profile"),
            step(
                "change_phone",
                ln(12) * slow,
                typed=1,
                hes=hes_base,
                api="/api/profile/phone",
                srv=dict(event_type="contact_change", payee_id=""),
            ),
            step("logout", ln(3) * slow),
        ]
    else:  # limit_change
        new_lim = LIMIT * 2 if c["peer"] == "small_business" else LIMIT + 1000
        S += [
            bal,
            step("settings", ln(5) * slow, api="/api/settings"),
            step(
                "limit_change",
                ln(10) * slow,
                typed=1,
                hes=hes_base,
                api="/api/limits/update",
                srv=dict(event_type="limit_change", limit_after=new_lim),
            ),
            step("logout", ln(3) * slow),
        ]
    return S


# ================= 1. NORMAL SESSIONS (including benign outliers & authorized agents) =================
for _ in range(N_NORMAL):
    c = cust[int(rng.integers(0, N_CUST))]
    # ~1.5% authorized aggregator / AI agent sessions (legitimate automation)
    if c["has_agent"] and rng.random() < 0.35:
        dev = dict(key="D-AGENT-" + hx(6), model="OAuthAggregator", os="Linux", app="api-v2", channel="authorized_agent")
        t0 = rand_time()
        S = [
            step("", 0.3, api="/api/login", srv=dict(event_type="signin", outcome="success", auth_method="oauth_aggregator"), gb=False, eum=True),
            step("", 0.2, api="/api/balance", gb=False, eum=True),
            step("", 0.2, api="/api/statements", gb=False, eum=True),
        ]
        emit(
            new_sid(),
            c,
            dev,
            t0,
            S,
            "agent",
            str(rng.choice(HOSTING)),
            "US",
            "Ashburn",
            "hosting",
            "normal",
            "normal",
            "authorized_agent_sync",
            channel_override="authorized_agent",
        )
        continue

    j = str(rng.choice(JN, p=c["w"]))
    dev = c["devs"][int(rng.integers(0, len(c["devs"])))]
    newdev = rng.random() < 0.07
    if newdev:
        dev = mk_dev()
    night = rng.random() < 0.05
    t0 = rand_time(3 if night else c["hour"])
    country, city = "US", c["city"]
    if rng.random() < 0.03:
        country, city, ipaddr, net = str(rng.choice(FCOUNTRY)), "Abroad", str(rng.choice(FOREIGN)), "wifi"
    else:
        home = rng.random() < 0.70
        ipaddr, net = (c["home_ip"], "wifi") if home else (str(rng.choice(CARRIER)), "cellular")
    S = normal_journey(c, j, newdev)
    for s in S:
        if s["screen"] in ("zelle", "wire", "add_payee") and rng.random() < 0.14:
            s["paste"], s["typed"] = 1, 0
    emit(
        new_sid(),
        c,
        dev,
        t0,
        S,
        "normal",
        ipaddr,
        country,
        city,
        net,
        "normal",
        "normal",
        j,
        adblock=rng.random() < 0.03,
    )

# ================= 2. BOTS / CREDENTIAL STUFFING =================
for _farm in range(4):
    dev = dict(key="D-" + hx(10), model="HeadlessChrome", os="Linux", app="web", channel="web")
    farm_ips = [ip() for _ in range(2)]
    base = rand_time()
    for _ in range(45):
        c = cust[int(rng.integers(0, N_CUST))]
        S = [login(c, True, dwell=0.6, fail=rng.random() < 0.92) for _ in range(int(rng.integers(1, 3)))]
        for s in S:
            s["gb"] = s["eum"] = False
            s["scripted"] = True
        emit(
            new_sid(),
            c,
            dev,
            base + pd.Timedelta(minutes=float(rng.uniform(0, 240))),
            S,
            "bot",
            str(rng.choice(farm_ips)),
            "US",
            "Unknown",
            "hosting",
            "bot_credential_stuffing",
            "bots_and_credential_stuffing",
            "check_only",
        )

# ================= 3. ACCOUNT TAKEOVER (scripted payment / in-app / limit-raise) =================
for k in range(140):
    c = cust[int(rng.integers(0, N_CUST))]
    dev = mk_dev()
    scripted = k < 85
    careful = (not scripted) and rng.random() < 0.60
    use_wire = rng.random() < 0.35
    rail = "wire" if use_wire else "zelle"
    t0 = rand_time(3 if not careful else c["hour"])
    if careful:
        ipaddr, country, city, net = ip(), "US", c["city"], "wifi"
    else:
        ipaddr, country, city, net = str(rng.choice(HOSTING)), str(rng.choice(FCOUNTRY)), "Abroad", "hosting"
    pid = f"P-{hx(8)}"
    fast = 1.0 if not careful else 2.2
    lim = LIMIT * (2 if c["peer"] == "small_business" else 1)

    S = [login(c, True, dwell=ln(4 * fast, 0.25), paste=1)]
    if careful and rng.random() < 0.4:
        S.append(step("check_balance", ln(4 * fast, 0.25), api="/api/balance"))
    S += [
        step("profile", ln(3 * fast, 0.25), api="/api/profile"),
        step(
            "change_phone",
            ln(10 * fast, 0.25),
            paste=1,
            api="/api/profile/phone",
            srv=dict(event_type="contact_change", payee_id=""),
        ),
    ]
    if rng.random() < 0.25:
        S.append(
            step(
                "limit_change",
                ln(6 * fast, 0.25),
                paste=1,
                api="/api/limits/update",
                srv=dict(event_type="limit_change", limit_after=lim + 2500),
            )
        )
    S.append(
        step(
            "add_payee",
            ln(9 * fast, 0.25),
            paste=1,
            api="/api/payee/add",
            srv=dict(event_type="payee_add", payee_id=pid),
        )
    )
    amt = float(lim if rng.random() < 0.45 else round(rng.uniform(0.4, 1.0) * lim, 2))
    pay = dict(event_type="payment", amount=amt, payment_type=rail, payee_id=pid)
    if scripted:
        S.append(step("", ln(3, 0.2), api=f"/api/{rail}/send", srv=pay, gb=False, eum=False, scripted=True))
    else:
        S += [
            step(rail, ln(5 * fast, 0.25), paste=1),
            step("confirm", ln(5 * fast, 0.25), api=f"/api/{rail}/send", srv=pay),
        ]
    emit(
        new_sid(),
        c,
        dev,
        t0,
        S,
        "ato_scripted" if scripted else "ato_inapp",
        ipaddr,
        country,
        city,
        net,
        "ato_scripted_payment" if scripted else "ato_in_app",
        "scripted_or_api_abuse" if scripted else "account_takeover",
        f"add_payee_{rail}",
    )

# ================= 4. SESSION HIJACK (mid-session device/IP/geo switch) =================
for _ in range(45):
    c = cust[int(rng.integers(0, N_CUST))]
    legit_dev = c["devs"][0]
    hijack_dev = mk_dev()
    hijack_ctx = dict(
        dev=hijack_dev,
        ip=str(rng.choice(HOSTING)),
        country=str(rng.choice(FCOUNTRY)),
        city="Abroad",
        net="hosting",
    )
    pid = f"P-{hx(8)}"
    use_wire = rng.random() < 0.40
    rail = "wire" if use_wire else "zelle"
    lim = LIMIT * (2 if c["peer"] == "small_business" else 1)
    amt = float(round(rng.uniform(0.6, 1.0) * lim, 2))

    S = [
        login(c, False),
        step("check_balance", ln(6), api="/api/balance"),
        step(
            "add_payee",
            ln(8),
            paste=1,
            api="/api/payee/add",
            srv=dict(event_type="payee_add", payee_id=pid),
            override_ctx=hijack_ctx,
        ),
        step(rail, ln(5), paste=1, override_ctx=hijack_ctx),
        step(
            "confirm",
            ln(5),
            api=f"/api/{rail}/send",
            srv=dict(event_type="payment", amount=amt, payment_type=rail, payee_id=pid),
            override_ctx=hijack_ctx,
        ),
    ]
    emit(
        new_sid(),
        c,
        legit_dev,
        rand_time(c["hour"]),
        S,
        "session_hijack",
        c["home_ip"],
        "US",
        c["city"],
        "wifi",
        "session_hijack",
        "session_hijack",
        f"add_payee_{rail}",
    )

# ================= 5. SCAM (authorized push payment / coaching) =================
for _ in range(70):
    c = cust[int(rng.integers(0, N_CUST))]
    dev = c["devs"][0]
    pid = f"P-{hx(8)}"
    use_wire = rng.random() < 0.45
    rail = "wire" if use_wire else "zelle"
    lim = LIMIT * (2 if c["peer"] == "small_business" else 1)
    big = round(min(lim, c["typ"] * rng.uniform(2.5, 8.0)), 2)
    hes = ln(3800, 0.45)
    S = [login(c, False, dwell=ln(8, 0.4))]
    if rng.random() < 0.6:
        S.append(step("check_balance", ln(20, 0.5), api="/api/balance"))
    S += [
        step(
            "add_payee",
            ln(50, 0.4),
            paste=int(rng.random() < 0.75),
            typed=int(rng.random() < 0.4),
            hes=hes,
            tab_blur=int(rng.integers(1, 5)),
            re_edits=int(rng.integers(1, 4)),
            api="/api/payee/add",
            srv=dict(event_type="payee_add", payee_id=pid),
        ),
        step(rail, ln(28, 0.4), typed=1, hes=hes, tab_blur=int(rng.integers(0, 3))),
        step(
            "confirm",
            ln(38, 0.4),
            hes=hes,
            tab_blur=int(rng.integers(0, 3)),
            warn=1,
            dismiss=int(rng.random() < 0.80),
            api=f"/api/{rail}/send",
            srv=dict(event_type="payment", amount=big, payment_type=rail, payee_id=pid),
        ),
    ]
    emit(
        new_sid(),
        c,
        dev,
        rand_time(c["hour"]),
        S,
        "scam",
        c["home_ip"],
        "US",
        c["city"],
        "wifi",
        "scam_app",
        "scam_authorized_push_payment",
        f"add_payee_{rail}",
    )

# ================= 6. MONEY MULE (money in, quickly out + shared mule payees) =================
SHARED_MULE_PAYEES = [f"P-MULE{i:03d}" for i in range(4)]
for m in rng.choice(N_CUST, 12, replace=False):
    c = cust[int(m)]
    for _ in range(3):
        tb = rand_time(14)
        inc = 0.0
        for _ in range(int(rng.integers(4, 9))):
            a = round(float(rng.uniform(150, 900)), 2)
            inc += a
            SP.append(
                dict(
                    event_ts=ts(tb + pd.Timedelta(minutes=float(rng.uniform(0, 180)))),
                    session_key="",
                    request_key="",
                    customer_key=c["ck"],
                    device_key="",
                    event_type="incoming_payment",
                    amount=a,
                    payment_type="zelle",
                    payee_id="SND-" + hx(6),
                    outcome="success",
                    ip="",
                    auth_method="",
                    channel="core_banking",
                    limit_after="",
                    ingest_delay_ms=100,
                )
            )
        pid = str(rng.choice(SHARED_MULE_PAYEES)) if rng.random() < 0.6 else f"P-{hx(8)}"
        out = round(min(LIMIT, inc * rng.uniform(0.6, 0.9)), 2)
        S = [
            login(c, False),
            step("check_balance", ln(5), api="/api/balance"),
            step("add_payee", ln(14), typed=2, api="/api/payee/add", srv=dict(event_type="payee_add", payee_id=pid)),
            step("zelle", ln(6), typed=1),
            step(
                "confirm",
                ln(6),
                api="/api/zelle/send",
                srv=dict(event_type="payment", amount=out, payment_type="zelle", payee_id=pid),
            ),
        ]
        emit(
            new_sid(),
            c,
            c["devs"][0],
            tb + pd.Timedelta(minutes=float(rng.uniform(185, 215))),
            S,
            "mule",
            c["home_ip"],
            "US",
            c["city"],
            "wifi",
            "mule_money_in_out",
            "money_mule",
            "add_payee_zelle",
        )

# ================= WRITE =================
pd.DataFrame(GB).sort_values("event_ts").to_csv(OUT + "glassbox_screens.csv", index=False)
pd.DataFrame(EUM).sort_values("request_ts").to_csv(OUT + "eum_requests.csv", index=False)
pd.DataFrame(SP).sort_values("event_ts").to_csv(OUT + "splunk_events.csv", index=False)
pd.DataFrame(VEN).to_csv(OUT + "vendor_decisions.csv", index=False)
pd.DataFrame(prof).to_csv(OUT + "customer_profile.csv", index=False)
lab = pd.DataFrame(LAB)
lab.to_csv(OUT + "labels.csv", index=False)
print("glassbox rows", len(GB), "| eum rows", len(EUM), "| splunk rows", len(SP), "| sessions", len(lab))
print(lab.fraud_type.value_counts())
print("\nBy journey_type:")
print(lab.journey_type.value_counts())
