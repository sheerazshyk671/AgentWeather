"""
LangGraph Multi-Agent Reasoning Graph
Requirement:
"All four agents are nodes of one LangGraph graph. They share one state, saved in the Forecast Ledger between runs.
The Forecast Agent runs every hour, after ingestion, followed by the Alert Agent and the Drift Agent;
the Weather Report Agent runs daily and after a new alert."
"""

from typing import TypedDict, Dict, Any, List, Optional
import pandas as pd
from datetime import datetime, timezone
import json
import os

from langgraph.graph import StateGraph, START, END

from src.agents.forecast_agent import run_forecast_agent
from src.agents.alert_agent import run_alert_agent
from src.agents.report_agent import run_weather_report_agent
from src.agents.drift_agent import run_drift_agent

class AgentWeatherState(TypedDict):
    timestamp: str
    latest_features_dict: Dict[str, Any]
    forecasts: Dict[str, float]
    alerts_data: Dict[str, Any]
    weather_report: str
    drift_data: Dict[str, Any]
    is_daily_run: bool

# Define Graph Nodes
def forecast_node(state: AgentWeatherState) -> AgentWeatherState:
    df_features = pd.DataFrame([state["latest_features_dict"]])
    forecasts = run_forecast_agent(df_features)
    state["forecasts"] = forecasts
    return state

def alert_node(state: AgentWeatherState) -> AgentWeatherState:
    alerts_data = run_alert_agent(state["forecasts"])
    state["alerts_data"] = alerts_data
    return state

def drift_node(state: AgentWeatherState) -> AgentWeatherState:
    # Use recent historical window to evaluate drift
    parquet_path = "data/historical_backfill.parquet"
    if os.path.exists(parquet_path):
        recent_df = pd.read_parquet(parquet_path).tail(100)
    else:
        recent_df = pd.DataFrame([state["latest_features_dict"]])

    drift_data = run_drift_agent(recent_df)
    state["drift_data"] = drift_data
    return state

def weather_report_node(state: AgentWeatherState) -> AgentWeatherState:
    report = run_weather_report_agent(state["forecasts"], state.get("alerts_data"))
    state["weather_report"] = report
    return state

def should_run_weather_report(state: AgentWeatherState) -> str:
    """
    Conditional Edge Router:
    "the Weather Report Agent runs daily and after a new alert."
    """
    has_alerts = state.get("alerts_data", {}).get("has_alerts", False)
    is_daily = state.get("is_daily_run", False)

    if has_alerts or is_daily or not state.get("weather_report"):
        return "weather_report_node"
    return END

def build_agentweather_graph():
    """Builds and compiles the full LangGraph state machine."""
    workflow = StateGraph(AgentWeatherState)

    # Register Nodes
    workflow.add_node("forecast_node", forecast_node)
    workflow.add_node("alert_node", alert_node)
    workflow.add_node("drift_node", drift_node)
    workflow.add_node("weather_report_node", weather_report_node)

    # Edges
    workflow.add_edge(START, "forecast_node")
    workflow.add_edge("forecast_node", "alert_node")
    workflow.add_edge("alert_node", "drift_node")

    # Conditional Branch: runs weather report if alert or daily, else finishes
    workflow.add_conditional_edges(
        "drift_node",
        should_run_weather_report,
        {
            "weather_report_node": "weather_report_node",
            END: END
        }
    )
    workflow.add_edge("weather_report_node", END)

    return workflow.compile()

def run_agentweather_pipeline(latest_features: Dict[str, Any], is_daily_run: bool = True) -> AgentWeatherState:
    """
    Executes the end-to-end multi-agent LangGraph workflow.
    Saves final state to the Forecast Ledger cache.
    """
    print("=" * 65)
    print("      AGENTWEATHER: LANGGRAPH MULTI-AGENT EXECUTION")
    print("=" * 65)

    graph = build_agentweather_graph()

    # Preserve the last generated weather report so non-daily/no-alert hourly runs
    # don't wipe it out from the dashboard
    state_path = "data/ledger/latest_agent_state.json"
    previous_report = ""
    if os.path.exists(state_path):
        try:
            with open(state_path, "r") as f:
                previous_report = json.load(f).get("weather_report", "") or ""
        except Exception:
            previous_report = ""

    initial_state: AgentWeatherState = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latest_features_dict": latest_features,
        "forecasts": {},
        "alerts_data": {},
        "weather_report": previous_report,
        "drift_data": {},
        "is_daily_run": is_daily_run
    }

    final_state = graph.invoke(initial_state)

    # Persist latest shared state
    os.makedirs("data/ledger", exist_ok=True)
    with open("data/ledger/latest_agent_state.json", "w") as f:
        # Convert non-serializable objects safely
        serializable = {
            k: v for k, v in final_state.items()
            if k != "latest_features_dict"
        }
        json.dump(serializable, f, indent=2)

    print("\n[✓] LANGGRAPH WORKFLOW EXECUTED SUCCESSFULLY!")
    return final_state

if __name__ == "__main__":
    from src.data_pipeline.fusion_imputation import fuse_current_observations
    latest = fuse_current_observations()
    run_agentweather_pipeline(latest, is_daily_run=True)
