"""그래프 조립: 노드 7개 + 비평가의 조건부 되돌림."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.graph import nodes
from src.graph.state import ExperimentState


def build_graph(checkpointer=None):
    g = StateGraph(ExperimentState)
    for name in ("data_audit", "correlation_feature_selection", "experiment_planner", "rolling_window_runner",
                 "evaluator_and_critic", "xai_attribution", "report_synthesizer"):
        g.add_node(name, getattr(nodes, name))
    g.add_edge(START, "data_audit")
    g.add_edge("data_audit", "correlation_feature_selection")
    g.add_edge("correlation_feature_selection", "experiment_planner")
    g.add_edge("experiment_planner", "rolling_window_runner")
    g.add_edge("rolling_window_runner", "evaluator_and_critic")
    g.add_conditional_edges("evaluator_and_critic", nodes.route_after_critic,
                            {"recalibrate": "experiment_planner", "refine": "correlation_feature_selection",
                             "xai": "xai_attribution"})
    g.add_edge("xai_attribution", "report_synthesizer")
    g.add_edge("report_synthesizer", END)
    return g.compile(checkpointer=checkpointer)
