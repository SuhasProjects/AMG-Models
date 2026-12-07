from flask import Flask, render_template, request, session, send_file, jsonify
import numpy as np
import pandas as pd
from io import BytesIO, StringIO
from pathlib import Path
import os
import re
import copy
import uuid
import tempfile
from functools import wraps
from session_store import FileSessionInterface

from monte_carlo.monte_carlo import load_price_data, calculate_returns
from reports.excel_report import (
    create_report_from_strategy_result, 
    generate_payoff_data, 
    calculate_trade_details, 
    _leg_pnl, 
    _leg_short_name,
    calculate_chart_range
)

from strategy.strategy import (
    create_leg,
    get_implied_volatility,
    price_leg,
    price_strategy,
    aggregate_legs,
    calculate_time_to_maturity,
    validate_leg,
)

app = Flask(__name__)
# Secure environment variable mapping for PaaS deployment
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "amg-options-tool-dev")

BASE_DIR = Path(__file__).resolve().parent


@app.context_processor
def _inject_asset_version():
    css_path = BASE_DIR / "static" / "style.css"
    version = int(css_path.stat().st_mtime) if css_path.exists() else 1
    return {"asset_version": version}


@app.after_request
def _disable_stale_static_cache(response):
    if request.path.startswith("/static/") or response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response
TEMPLATE_PATH = BASE_DIR / "templates" / "AMG_Excel.xlsx"
SESSION_STORAGE_ROOT = Path(os.environ.get(
    "SESSION_STORAGE_ROOT", str(Path(tempfile.gettempdir()) / "amg_options_sessions")
))
app.config["SESSION_STORAGE_ROOT"] = SESSION_STORAGE_ROOT
app.session_interface = FileSessionInterface()
app.teardown_request(app.session_interface.release_session)


def _get_user_session_dir():
    """Return an isolated per-user directory so downloads & large pastes never collide."""
    sid = session.get("sid")
    if not sid or not re.fullmatch(r"[0-9a-f]{32}", str(sid)):
        sid = uuid.uuid4().hex
        session["sid"] = sid
        session.modified = True
    user_dir = Path(app.config["SESSION_STORAGE_ROOT"]) / sid
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir


def _load_session_historical_text():
    path = _get_user_session_dir() / "historical_data.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return session.get("historical_data", "")


def _save_session_historical_text(text):
    path = _get_user_session_dir() / "historical_data.txt"
    path.write_text(text or "", encoding="utf-8")
    # Remove any legacy large string from cookie session to avoid 4KB cookie overflow
    session.pop("historical_data", None)


def _sanitize_filename_part(text):
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (text or "").strip()).strip("_")
    return cleaned[:40]


def _build_download_filename(ticker="", strategy_name=""):
    parts = []
    t_part = _sanitize_filename_part(ticker).upper()
    s_part = _sanitize_filename_part(strategy_name)
    if t_part:
        parts.append(t_part)
    if s_part:
        parts.append(s_part)
    if parts:
        return "_".join(parts) + "_AMG_Report.xlsx"
    return "AMG_Options_Report.xlsx"


@app.route("/download-report")
def download_report():
    if not session.get("report_ready"):
        return "Generate a report for the current strategy first.", 404
    user_report_path = _get_user_session_dir() / "AMG_Options_Report.xlsx"
    legs = session.get("legs", [])
    totals = session.get("totals", None)

    if not user_report_path.exists():
        if not legs or totals is None:
            return "No report has been generated yet.", 404
        spot_price = session.get("spot_price", legs[0]["S"])
        create_report_from_strategy_result(
            strategy_result={"legs": legs, "totals": totals},
            spot_price=spot_price,
            template_path=TEMPLATE_PATH,
            output_path=user_report_path,
            sector=session.get("sector", ""),
            strategy_name=session.get("strategy_name", ""),
        )

    buf = BytesIO(user_report_path.read_bytes())
    buf.seek(0)
    download_name = _build_download_filename(
        ticker=session.get("ticker", ""),
        strategy_name=session.get("strategy_name", ""),
    )

    return send_file(
        buf,
        as_attachment=True,
        download_name=download_name,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

DEFAULT_FORM_VALUES = {
    "asset_class": "equity",
    "option_type": "call",
    "position": "long",
    "contracts": "1",
    "multiplier": "100",
    "current_date": "",
    "expiration_date": "",
    "K": "",
    "r": "",
    "foreign_risk_free_rate": "",
    "q": "0",
    "actual_price": "",
    "volatility_method": "manual",
    "volatility": "",
}


def _extract_form_values(form):
    """Capture leg form inputs so they persist across submissions."""
    return {k: form.get(k, default) for k, default in DEFAULT_FORM_VALUES.items()}


def _leg_to_form_values(leg):
    """Populate leg form inputs from an existing stored leg (converting decimals to %)."""
    raw_r = leg.get("risk_free_rate", leg.get("r", None))
    return {
        "asset_class": leg.get("asset_class", "equity"),
        "option_type": leg.get("option_type", "call"),
        "position": leg.get("position", "long"),
        "contracts": str(leg.get("contracts", 1)),
        "multiplier": str(int(leg["multiplier"]) if float(leg.get("multiplier", 100)).is_integer() else leg.get("multiplier", 100)),
        "current_date": leg.get("current_date", ""),
        "expiration_date": leg.get("expiration_date", ""),
        "K": str(leg.get("K", "")),
        "r": "" if raw_r is None or str(raw_r) == "" else f"{float(raw_r) * 100.0:.6g}",
        "foreign_risk_free_rate": "" if leg.get("rf") is None else f"{float(leg['rf']) * 100.0:.6g}",
        "q": f"{float(leg.get('q', 0)) * 100.0:.6g}",
        "actual_price": str(leg.get("actual_price", "")),
        "volatility_method": leg.get("volatility_method", "manual"),
        "volatility": "" if leg.get("sigma") is None else f"{float(leg['sigma']) * 100.0:.6g}",
    }


def _parse_historical_or_manual_spot(historical_text, manual_spot_str):
    """Resolve Spot Price S from pasted historical data, or from manual_spot when testing without history."""
    if historical_text and historical_text.strip():
        data = pd.read_csv(StringIO(historical_text), sep=None, engine="python")
        cleaned_data = load_price_data(data)
        S = float(cleaned_data["Last Price"].iloc[-1])
        return S, cleaned_data, data

    if manual_spot_str is not None and str(manual_spot_str).strip() != "":
        S = float(str(manual_spot_str).replace(",", "").replace("$", "").strip())
        if not np.isfinite(S) or S <= 0:
            raise ValueError("Manual Spot Price must be greater than 0.")
        return S, None, None

    raise ValueError(
        "Provide Historical Data, or enter a Spot Price (S) to test without historical data."
    )


def _collect_data_warnings(historical_text, cleaned_data, legs):
    """Return non-blocking sanity warnings for suspicious pastes or unit mismatches."""
    warnings = []

    if historical_text and historical_text.strip() and cleaned_data is not None:
        raw_lines = [
            ln.strip()
            for ln in historical_text.strip().splitlines()
            if ln.strip() and any(ch.isdigit() for ch in ln)
        ]
        dropped_rows = max(0, len(raw_lines) - len(cleaned_data))
        if dropped_rows >= 3:
            warnings.append(
                f"{dropped_rows} rows in Historical Data could not be parsed and were skipped — check for DD/MM/YYYY date formatting or malformed values."
            )

        if len(cleaned_data) < 30:
            warnings.append(
                f"Only {len(cleaned_data)} valid price observations found (at least 30 returns are required to run GARCH Monte Carlo)."
            )
        elif len(cleaned_data) < 60:
            warnings.append(
                f"Historical sample is relatively short ({len(cleaned_data)} observations); 60+ trading days are recommended for stable GARCH estimation."
            )

        rets = calculate_returns(cleaned_data)
        if not rets.empty:
            max_idx = int(np.argmax(np.abs(rets.to_numpy())))
            max_move = float(rets.iloc[max_idx])
            if abs(max_move) > 0.30:
                jump_date = cleaned_data["Date"].iloc[max_idx + 1].strftime("%Y-%m-%d")
                pct_move = (np.exp(max_move) - 1.0) * 100.0
                warnings.append(
                    f"Large single-day move ({pct_move:+.1f}% on {jump_date}) detected in Historical Data — check for unadjusted stock splits, contract rolls, or paste typos."
                )

    for i, l in enumerate(legs or [], start=1):
        s_val = float(l.get("S", 0) or 0)
        k_val = float(l.get("K", 0) or 0)
        if s_val > 0 and k_val > 0 and (k_val > 3.0 * s_val or k_val < s_val / 3.0):
            warnings.append(
                f"Leg {i} strike ({k_val:g}) is more than 3× away from Spot ({s_val:g}) — verify both use the same quoting units."
            )

        r_pct = float(l.get("risk_free_rate", l.get("r", 0)) or 0) * 100.0
        if 0 < r_pct < 0.25:
            warnings.append(
                f"Leg {i} Risk-Free Rate is {r_pct:g}% — inputs now use percentages (e.g. enter 4.5 for 4.5%)."
            )
        elif r_pct > 25.0:
            warnings.append(
                f"Leg {i} Risk-Free Rate ({r_pct:g}%) is unusually high — verify percentage input."
            )

        sig_pct = float(l.get("sigma", 0) or 0) * 100.0
        if l.get("volatility_method") == "manual" and 0 < sig_pct < 1.0:
            warnings.append(
                f"Leg {i} Volatility is {sig_pct:g}% — inputs now use percentages (e.g. enter 25 for 25%)."
            )
        elif sig_pct > 250.0:
            warnings.append(
                f"Leg {i} Volatility ({sig_pct:.1f}%) is unusually high — verify option pricing inputs."
            )

    return warnings


def _price_strategy_analytical_only(legs, spot_override=None):
    """Price and aggregate legs analytically when testing without historical data / Monte Carlo."""
    priced_legs = []
    for raw_leg in legs:
        leg_copy = copy.deepcopy(raw_leg)
        if spot_override is not None and spot_override > 0:
            leg_copy["S"] = float(spot_override)
        p_leg = price_leg(leg_copy)
        p_leg["mc_price"] = None
        p_leg["garch_volatility"] = None
        p_leg["garch_horizon"] = None
        priced_legs.append(p_leg)

    totals = aggregate_legs(priced_legs)
    totals["mc_price"] = None
    totals["garch_volatility"] = None
    return {"legs": priced_legs, "totals": totals, "garch_volatility": None}


def _calculate_strategy(legs, historical_text, manual_spot):
    """Calculate from current inputs without mutating saved legs on failure."""
    spot_fallback = manual_spot or str(legs[0].get("S", ""))
    spot, cleaned, historical = _parse_historical_or_manual_spot(
        historical_text, spot_fallback
    )
    if historical is None:
        result = _price_strategy_analytical_only(legs, spot_override=spot)
    else:
        working_legs = copy.deepcopy(legs)
        for leg in working_legs:
            leg["S"] = spot
        result = price_strategy(
            historical_data=historical, legs=working_legs,
            n_paths=10000, trading_days=252, seed=42,
        )
    return result, spot, cleaned


def _build_priced_leg_from_form():
    """Parse, validate, and price a single option leg from request.form."""
    historical_text = (request.form.get("historical_data") or "").strip()
    manual_spot_str = request.form.get("manual_spot", "")
    S, cleaned_data, _ = _parse_historical_or_manual_spot(historical_text, manual_spot_str)

    asset_class = _required_form_value("asset_class")
    K = float(_required_form_value("K"))
    current_date = _required_form_value("current_date")
    expiration_date = _required_form_value("expiration_date")
    r = float(_required_form_value("r")) / 100.0
    q = float(request.form.get("q", "0") or 0) / 100.0
    option_type = _required_form_value("option_type")
    position = _required_form_value("position")

    contracts = int(request.form.get("contracts", "1"))
    multiplier = float(request.form.get("multiplier", "100"))
    if contracts <= 0 or not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Contracts and contract size must both be greater than 0.")
    quantity = contracts * multiplier

    actual_price = float(request.form.get("actual_price", "0"))
    if not np.isfinite(actual_price) or actual_price < 0:
        raise ValueError("Bloomberg option price cannot be negative.")

    rf = None
    if asset_class.lower() == "fx":
        rf = float(_required_form_value("foreign_risk_free_rate")) / 100.0

    T = calculate_time_to_maturity(current_date, expiration_date)
    volatility_method = _required_form_value("volatility_method")

    iv_q = q
    if asset_class.lower() == "fx":
        iv_q = rf
    elif asset_class.lower() == "futures":
        iv_q = r

    if volatility_method == "manual":
        sigma = float(_required_form_value("volatility")) / 100.0
    elif volatility_method == "implied":
        sigma = get_implied_volatility(
            market_price=actual_price,
            S=S, K=K, T=T, r=r, q=iv_q,
            option_type=option_type,
        )
    else:
        raise ValueError("Invalid volatility input method.")

    leg = create_leg(
        asset_class=asset_class, S=S, K=K,
        current_date=current_date, expiration_date=expiration_date,
        r=r, q=q, sigma=sigma, option_type=option_type,
        position=position, quantity=quantity, rf=rf,
        actual_price=actual_price,
    )

    leg = price_leg(leg)
    leg["actual_price"] = actual_price
    leg["risk_free_rate"] = r
    leg["volatility_method"] = volatility_method
    leg["current_date"] = current_date
    leg["expiration_date"] = expiration_date
    leg["contracts"] = contracts
    leg["multiplier"] = multiplier
    leg["mc_price"] = None
    leg["garch_volatility"] = None

    return leg, cleaned_data, historical_text


# -------------------------------------------------------------------
# MAIN DASHBOARD / REPORT GENERATOR
# -------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    cleaned_data = None
    error = None
    leg = None

    legs = session.get("legs", [])
    totals = session.get("totals", None)
    historical_data_text = _load_session_historical_text()
    manual_spot = session.get("manual_spot", "")
    ticker = session.get("ticker", "")
    sector = session.get("sector", "")
    strategy_name = session.get("strategy_name", "")
    form_values = session.get("last_form_values", DEFAULT_FORM_VALUES.copy())
    editing_index = session.get("editing_index", None)

    if request.method == "POST":
        action = request.form.get("action")

        if action == "done" and "asset_class" in request.form:
            form_values = _extract_form_values(request.form)
            session["last_form_values"] = form_values

        market_changed = (
            "historical_data" in request.form
            and request.form["historical_data"] != historical_data_text
        ) or (
            "manual_spot" in request.form
            and request.form["manual_spot"].strip() != manual_spot
        )
        if market_changed or action in ("done", "generate"):
            totals = None
            session["totals"] = None
            session["report_ready"] = False

        if "historical_data" in request.form:
            submitted_hist = request.form.get("historical_data", "")
            if action != "clear":
                historical_data_text = submitted_hist
                _save_session_historical_text(historical_data_text)

        if "manual_spot" in request.form and action != "clear":
            manual_spot = request.form.get("manual_spot", "").strip()
            session["manual_spot"] = manual_spot

        for meta_key in ("ticker", "sector", "strategy_name"):
            if meta_key in request.form and action != "clear":
                session[meta_key] = request.form.get(meta_key, "").strip()
        ticker = session.get("ticker", "")
        sector = session.get("sector", "")
        strategy_name = session.get("strategy_name", "")

        try:
            if action == "clear":
                session["legs"] = []
                session["totals"] = None
                session["report_ready"] = False
                session["editing_index"] = None
                session["manual_spot"] = ""
                session["ticker"] = ""
                session["sector"] = ""
                session["strategy_name"] = ""
                session.pop("spot_price", None)
                form_values = DEFAULT_FORM_VALUES.copy()
                session["last_form_values"] = form_values
                historical_data_text = ""
                _save_session_historical_text("")
                user_report = _get_user_session_dir() / "AMG_Options_Report.xlsx"
                if user_report.exists():
                    user_report.unlink()
                session.modified = True
                legs = []
                totals = None
                editing_index = None
                manual_spot = ""
                ticker = ""
                sector = ""
                strategy_name = ""

            elif action == "add_leg":
                form_values = _extract_form_values(request.form)
                session["last_form_values"] = form_values
                leg, cleaned_data, historical_data_text = _build_priced_leg_from_form()
                legs.append(leg)
                session["legs"] = legs
                session["spot_price"] = float(leg["S"])
                session["totals"] = None
                session["report_ready"] = False
                session["editing_index"] = None
                session.modified = True
                totals = None
                editing_index = None

            elif action == "edit_leg":
                idx = int(request.form.get("leg_index", -1))
                if idx < 0 or idx >= len(legs):
                    raise ValueError("Selected leg not found.")
                editing_index = idx
                form_values = _leg_to_form_values(legs[idx])
                session["editing_index"] = editing_index
                session["last_form_values"] = form_values
                session.modified = True

            elif action == "cancel_edit":
                editing_index = None
                session["editing_index"] = None
                session.modified = True

            elif action == "update_leg":
                idx = int(request.form.get("edit_index", -1))
                if idx < 0 or idx >= len(legs):
                    raise ValueError("Selected leg not found.")
                form_values = _extract_form_values(request.form)
                session["last_form_values"] = form_values
                leg, cleaned_data, historical_data_text = _build_priced_leg_from_form()
                legs[idx] = leg
                session["legs"] = legs
                session["spot_price"] = float(leg["S"])
                session["totals"] = None
                session["report_ready"] = False
                session["editing_index"] = None
                session.modified = True
                totals = None
                editing_index = None

            elif action == "delete_leg":
                idx = int(request.form.get("leg_index", -1))
                if idx < 0 or idx >= len(legs):
                    raise ValueError("Selected leg not found.")
                legs.pop(idx)
                session["legs"] = legs
                session["totals"] = None
                session["report_ready"] = False
                if editing_index == idx:
                    editing_index = None
                elif editing_index is not None and editing_index > idx:
                    editing_index -= 1
                session["editing_index"] = editing_index
                session.modified = True
                totals = None

            elif action == "done":
                if not legs:
                    raise ValueError("Add at least one option before calculating.")

                hist_input = request.form.get("historical_data")
                if hist_input is not None:
                    historical_data_text = hist_input
                    _save_session_historical_text(historical_data_text)

                strategy_result, spot_val, cleaned_data = _calculate_strategy(
                    legs, historical_data_text, manual_spot
                )

                legs = strategy_result["legs"]
                totals = strategy_result["totals"]

                session["legs"] = legs
                session["totals"] = totals
                session["spot_price"] = float(spot_val)
                session["report_ready"] = False
                session.modified = True

            elif action == "generate":
                if not legs:
                    raise ValueError("Add at least one option leg before generating a report.")

                hist_input = request.form.get("historical_data")
                if hist_input is not None:
                    historical_data_text = hist_input
                    _save_session_historical_text(historical_data_text)

                strategy_result, spot_price, cleaned_data = _calculate_strategy(
                    legs, historical_data_text, manual_spot
                )
                legs = strategy_result["legs"]
                totals = strategy_result["totals"]
                session["legs"] = legs
                session["totals"] = totals
                session["spot_price"] = float(spot_price)

                strategy_result = {
                    "legs": legs,
                    "totals": totals,
                    "garch_volatility": totals.get("garch_volatility"),
                }
                user_report_path = _get_user_session_dir() / "AMG_Options_Report.xlsx"

                create_report_from_strategy_result(
                    strategy_result=strategy_result,
                    spot_price=spot_price,
                    template_path=TEMPLATE_PATH,
                    output_path=user_report_path,
                    sector=sector,
                    strategy_name=strategy_name,
                )

                session["report_ready"] = True
                session.modified = True

        except Exception as exc:
            error = str(exc)
            if action in ("add_leg", "update_leg"):
                form_values = _extract_form_values(request.form)

    if cleaned_data is None and historical_data_text and historical_data_text.strip():
        try:
            _, cleaned_data, _ = _parse_historical_or_manual_spot(historical_data_text, manual_spot)
        except Exception:
            cleaned_data = None

    warnings = _collect_data_warnings(historical_data_text, cleaned_data, legs)
    download_filename = _build_download_filename(ticker=ticker, strategy_name=strategy_name)

    return render_template(
        "index.html",
        cleaned_data=cleaned_data,
        error=error,
        warnings=warnings,
        leg=leg,
        legs=legs,
        totals=totals,
        historical_data=historical_data_text,
        manual_spot=manual_spot,
        ticker=ticker,
        sector=sector,
        strategy_name=strategy_name,
        download_filename=download_filename,
        form_values=form_values,
        editing_index=editing_index,
        report_ready=session.get("report_ready", False),
    )


# -------------------------------------------------------------------
# VISUALIZATION PAGES (No historical data required)
# -------------------------------------------------------------------

@app.route('/pnl')
def pnl_page():
    return render_template('pnl.html')
@app.route('/greeks')
def greeks_page():
    return render_template('greeks.html')
@app.route('/methodology')
def methodology_page():
    return render_template('methodology.html')

def _safe_float(value, default=0.0):
    """Safely cast empty strings or partial inputs to a float without crashing."""
    if value is None or str(value).strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError("Pricing inputs must be numeric.") from None

def _parse_sandbox_leg_dict(data, global_spot, global_tte=30):
    """Helper to parse a leg from JSON without requiring historical data."""
    asset_class = data.get("asset_class", "equity")
    K = _safe_float(data.get("K"), 100.0)
    r = _safe_float(data.get("r"), 0.05)
    q = _safe_float(data.get("q"), 0.0)
    option_type = data.get("option_type", "call")
    position = data.get("position", "long")
    
    contracts = int(_safe_float(data.get("contracts"), 1))
    multiplier = _safe_float(data.get("multiplier"), 100.0)
    if contracts <= 0 or multiplier <= 0:
        raise ValueError("Contracts and contract size must both be greater than 0.")
    quantity = contracts * multiplier
    
    actual_price = _safe_float(data.get("actual_price"), 0.0)
    if not np.isfinite(actual_price) or actual_price < 0:
        raise ValueError("Option price must be a finite, non-negative number.")
    
    T = max(1, _safe_float(global_tte, 30)) / 365.0 
    rf = _safe_float(data.get("foreign_risk_free_rate"), 0.0) if asset_class == "fx" else None

    volatility_method = data.get("volatility_method", "manual")
    iv_q = rf if asset_class == "fx" else (r if asset_class == "futures" else q)
    validate_leg(
        asset_class=asset_class, S=global_spot, K=K, T=T, r=r, q=q,
        sigma=0.2, option_type=option_type, position=position,
        quantity=quantity, rf=rf,
    )
    
    if volatility_method == "manual":
        sigma = _safe_float(data.get("volatility"), 0.2)
    elif volatility_method == "implied":
        sigma = get_implied_volatility(actual_price, global_spot, K, T, r, iv_q, option_type)
    else:
        raise ValueError("Invalid volatility input method.")

    leg = create_leg(
        asset_class=asset_class, S=global_spot, K=K, current_date="2025-01-01", 
        expiration_date="2025-01-31", r=r, q=q, sigma=sigma, 
        option_type=option_type, position=position, quantity=quantity, 
        rf=rf, actual_price=actual_price
    )
    leg["T"] = T # Override with exact TTE
    leg["volatility_method"] = volatility_method
    return price_leg(leg)


def _sandbox_inputs():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Provide a JSON object with strategy legs.")
    spot = _safe_float(data.get("spot_price"), 100)
    tte = _safe_float(data.get("tte_days"), 30)
    if not np.isfinite(spot) or spot <= 0 or not np.isfinite(tte) or tte <= 0:
        raise ValueError("Spot price and days to expiry must be positive, finite numbers.")
    legs = data.get("legs", [])
    if not isinstance(legs, list) or not legs or not all(isinstance(leg, dict) for leg in legs):
        raise ValueError("Provide at least one valid option leg.")
    return spot, tte, legs


def _sandbox_errors(view):
    @wraps(view)
    def checked(*args, **kwargs):
        try:
            return view(*args, **kwargs)
        except (ValueError, TypeError, OverflowError) as exc:
            return jsonify({"error": str(exc)}), 400
    return checked


def _build_wide_spot_grid(spot, legs, min_floor=0.0, core_points=120, wing_points=120):
    """
    Build a wide underlying price grid so panning and zooming out never cut off
    curves abruptly, while returning the focused initial viewport [view_low, view_high].
    Exact spot and strike values are included so payoff kinks stay sharp at any zoom.
    """
    strikes = [float(l.get("K", 0)) for l in legs if float(l.get("K", 0)) > min_floor]
    relevant = [spot] + strikes
    low_anchor = min(relevant)
    high_anchor = max(relevant)
    base_span = max(high_anchor - low_anchor, spot * 0.20, 2.0)
    view_low = max(min_floor, low_anchor - 0.60 * base_span)
    view_high = high_anchor + 0.60 * base_span
    if view_high <= view_low:
        view_high = view_low + max(spot * 0.20, 2.0)

    max_anchor = max([spot, view_high] + strikes)
    grid_low = min_floor
    grid_high = max(max_anchor * 2.5, view_high * 1.8, 10.0)

    left_wing = (
        list(pd.Series(range(wing_points // 2 + 1)).mul((view_low - grid_low) / max(wing_points // 2, 1)).add(grid_low))
        if view_low > grid_low
        else []
    )
    core = [
        view_low + i * (view_high - view_low) / max(core_points - 1, 1)
        for i in range(core_points)
    ]
    right_count = max(wing_points - len(left_wing), 20)
    right_wing = [
        view_high + i * (grid_high - view_high) / max(right_count - 1, 1)
        for i in range(right_count)
    ]

    exact_knots = [p for p in ([spot] + strikes) if p >= min_floor]
    combined = sorted({round(float(x), 6) for x in (left_wing + core + right_wing + exact_knots) if x >= min_floor})
    return combined, [round(float(view_low), 6), round(float(view_high), 6)]


def _calculate_breakevens(legs):
    """Calculate exact analytical expiration breakeven underlying prices."""
    if not legs:
        return []
    strikes = sorted({
        float(l.get("K", 0))
        for l in legs
        if float(l.get("K", 0)) > 0
    })
    max_k = max(strikes) if strikes else 100.0
    knots = [0.0] + strikes + [max(max_k * 5.0, max_k + 500.0)]

    def total_pnl(s):
        return sum(_leg_pnl(s, l) for l in legs)

    roots = []
    for i in range(len(knots) - 1):
        x0, x1 = knots[i], knots[i + 1]
        if x1 <= x0:
            continue
        y0, y1 = total_pnl(x0), total_pnl(x1)
        if abs(y0) <= 1e-9 and abs(y1) > 1e-9 and x0 > 0:
            roots.append(round(x0, 4))
        elif y0 * y1 < 0:
            root = x0 - y0 * (x1 - x0) / (y1 - y0)
            if root >= 0:
                roots.append(round(root, 4))
    if abs(total_pnl(knots[-1])) <= 1e-9 and len(knots) >= 2 and abs(total_pnl(knots[-2])) > 1e-9:
        roots.append(round(knots[-1], 4))

    # Deduplicate close roots
    deduped = []
    for r_val in sorted(roots):
        if not deduped or abs(r_val - deduped[-1]) > 1e-3:
            deduped.append(round(r_val, 2))
    return deduped


@app.route('/api/session-strategy', methods=['GET'])
def api_session_strategy():
    """Return the active Report Generator strategy from session for P/L & Greeks tabs."""
    legs = session.get("legs", [])
    if not legs:
        return jsonify({"has_strategy": False, "legs": []})

    spot = float(session.get("spot_price") or legs[0].get("S", 100.0))
    tte_days = max(1, min(365, int(round(float(legs[0].get("T", 30 / 365.0)) * 365))))
    r_pct = round(float(legs[0].get("risk_free_rate", legs[0].get("r", 0.05))) * 100.0, 4)

    serialized = []
    for l in legs:
        act_p = float(l.get("actual_price", 0) or 0)
        theo_p = float(l.get("price", 0) or 0)
        eff_price = act_p if act_p > 1e-8 else round(theo_p, 4)
        serialized.append({
            "position": l.get("position", "long"),
            "option_type": l.get("option_type", "call"),
            "K": float(l.get("K", spot)),
            "actual_price": eff_price,
            "iv_pct": round(float(l.get("sigma", 0.2)) * 100.0, 2),
            "contracts": int(l.get("contracts", 1)),
            "multiplier": float(l.get("multiplier", 100)),
            "asset_class": l.get("asset_class", "equity"),
            "q": float(l.get("q", 0)),
            "foreign_risk_free_rate": l.get("rf"),
            "volatility_method": l.get("volatility_method", "implied"),
        })

    return jsonify({
        "has_strategy": True,
        "spot_price": round(spot, 4),
        "tte_days": tte_days,
        "r_pct": r_pct,
        "legs": serialized,
    })


@app.route('/api/pnl', methods=['POST'])
@_sandbox_errors
def api_pnl():
    spot, tte_days, raw_legs = _sandbox_inputs()
    
    parsed_legs = [_parse_sandbox_leg_dict(l, spot, tte_days) for l in raw_legs]
    
    if not parsed_legs:
        return jsonify({"error": "No legs provided."}), 400

    grid, view_x_range = _build_wide_spot_grid(spot, parsed_legs, min_floor=0.0)
    details = calculate_trade_details(parsed_legs)
    breakevens = _calculate_breakevens(parsed_legs)
    details["breakevens"] = breakevens
    
    chart_data = {
        "underlying": grid,
        "total": [sum(_leg_pnl(u, l) for l in parsed_legs) for u in grid],
        "leg_series": [
            {
                "label": _leg_short_name(l),
                "values": [_leg_pnl(u, l) for u in grid],
            }
            for l in parsed_legs
        ],
        "view_x_range": view_x_range,
        "breakevens": breakevens,
    }
    return jsonify({"chart": chart_data, "details": details})

@app.route('/api/greeks', methods=['POST'])
@_sandbox_errors
def api_greeks():
    spot, tte_days, raw_legs = _sandbox_inputs()
    
    parsed_legs = [_parse_sandbox_leg_dict(l, spot, tte_days) for l in raw_legs]

    if not parsed_legs:
        return jsonify({"error": "No legs provided."}), 400
    
    min_positive_spot = max(0.01, spot * 0.02)
    grid, view_x_range = _build_wide_spot_grid(
        spot, parsed_legs, min_floor=min_positive_spot, core_points=110, wing_points=90
    )
    
    results = {
        'chart': {
            'underlying': [], 'payoff_exp': [], 'pnl_tte': [], 
            'delta': [], 'gamma': [], 'vega': [], 'theta': [], 'rho': [],
            'view_x_range': view_x_range,
        },
        'aggregates': {},
        'legs': []
    }
    
    # --- Calculate Current State (Top Bar Aggregates & Table Details) ---
    current_priced_legs = []
    initial_cost = 0
    for l in parsed_legs:
        temp_l = copy.deepcopy(l)
        temp_l['S'] = spot
        temp_l['T'] = max(1, tte_days) / 365.0
        try:
            p_leg = price_leg(temp_l)
            current_priced_legs.append(p_leg)
            # Track cost basis: use entered Price, or lock in calculated BSM price at entry spot when in IV-input mode
            qty = p_leg.get("quantity", 1)
            sign = 1 if p_leg.get("position") == "long" else -1
            unit_cost = p_leg.get("actual_price", 0)
            if unit_cost <= 1e-8:
                unit_cost = p_leg.get("price", 0)
                l["actual_price"] = unit_cost
            initial_cost += unit_cost * qty * sign
        except:
            pass
            
    current_totals = aggregate_legs(current_priced_legs)
    
    results['aggregates'] = {
        'delta': current_totals.get('delta', 0),
        'gamma': current_totals.get('gamma', 0),
        'vega': current_totals.get('vega', 0) / 100.0,
        'theta': current_totals.get('theta', 0) / 365.0,
        'rho': current_totals.get('rho', 0) / 100.0,
        'theor': current_totals.get('price', 0),
        'cost': initial_cost
    }
    
    for leg in current_priced_legs:
        results['legs'].append({
            'iv': leg.get('sigma', 0) * 100, # Display as percentage
            'theor': leg.get('price', 0),
            'delta': leg.get('delta', 0),
            'gamma': leg.get('gamma', 0),
            'vega': leg.get('vega', 0) / 100.0,
            'theta': leg.get('theta', 0) / 365.0,
            'rho': leg.get('rho', 0) / 100.0
        })
        
    # --- Calculate Chart Arrays across the wide grid ---
    for current_spot in grid:
        results['chart']['underlying'].append(current_spot)
        
        priced_legs = []
        theo_value_tte = 0
        for leg in parsed_legs:
            temp_leg = copy.deepcopy(leg)
            temp_leg['S'] = current_spot
            temp_leg['T'] = max(1, tte_days) / 365.0 
            try:
                p_leg = price_leg(temp_leg)
                priced_legs.append(p_leg)
                qty = p_leg.get("quantity", 1)
                sign = 1 if p_leg.get("position") == "long" else -1
                theo_value_tte += p_leg.get("price", 0) * qty * sign
            except:
                pass
        
        totals = aggregate_legs(priced_legs)
        payoff_exp = sum(_leg_pnl(current_spot, l) for l in priced_legs)
        
        results['chart']['payoff_exp'].append(payoff_exp)
        results['chart']['pnl_tte'].append(theo_value_tte - initial_cost)
        results['chart']['delta'].append(totals.get('delta', 0))
        results['chart']['gamma'].append(totals.get('gamma', 0))
        results['chart']['vega'].append(totals.get('vega', 0) / 100.0) 
        results['chart']['theta'].append(totals.get('theta', 0) / 365.0) 
        results['chart']['rho'].append(totals.get('rho', 0) / 100.0) 
            
    return jsonify(results)


def _required_form_value(name):
    value = request.form.get(name)
    if value is None or not value.strip():
        raise ValueError(f"Missing form field: {name}")
    return value.strip()

if __name__ == "__main__":
    app.run(debug=True)
