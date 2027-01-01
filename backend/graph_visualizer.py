"""Knowledge graph visualizer.

This module builds an evidence graph from extracted clinical entities
and exports it as a self-contained HTML/SVG document.

Entities schema (best-effort; may include optional keys):
{
  "diseases": [...],
  "symptoms": [...],
  "medications": [...],

  // Optional (UI/feature expansion)
  "lab_tests": [...],
  "risk_factors": [...],
  "treatments": [...],
  "contraindications": [...],

  // Optional drug-interaction graph expansion
  "drug_interactions": [
    {"name": "...", "severity": "...", "evidence": "...", "recommendation": "...", "drugs": ["A","B"]}
  ],

  // Optional generic edges (advanced)
  "relationships": [
    {"source": "...", "target": "...", "kind": "indicates|treats|contraindicates|interacts|associated_with"}
  ]
}
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Dict


def build_graph(entities: Dict[str, Any]):
    """
    Build an evidence graph from extracted clinical entities.

    This function is intentionally tolerant to missing/partial schemas so the UI
    can expand without breaking older backend extractors.
    """
    import networkx as nx

    G = nx.Graph()

    diseases = entities.get("diseases", []) or []
    symptoms = entities.get("symptoms", []) or []
    medications = entities.get("medications", []) or []

    lab_tests = entities.get("lab_tests", []) or []
    risk_factors = entities.get("risk_factors", []) or []
    treatments = entities.get("treatments", []) or []
    contraindications = entities.get("contraindications", []) or []

    # Back-compat: add original nodes/edges
    for disease in diseases:
        G.add_node(disease, kind="disease")

    for symptom in symptoms:
        G.add_node(symptom, kind="symptom")
        for disease in diseases:
            G.add_edge(symptom, disease, kind="indicates")

    for medication in medications:
        G.add_node(medication, kind="medication")
        for disease in diseases:
            G.add_edge(medication, disease, kind="treats")

    # Expansion node types: lab/risk/treatment/contraindications
    for lab in lab_tests:
        G.add_node(lab, kind="lab_test")

    for factor in risk_factors:
        G.add_node(factor, kind="risk_factor")

    for treatment in treatments:
        G.add_node(treatment, kind="treatment")

    for contra in contraindications:
        G.add_node(contra, kind="contraindication")

    # Best-effort edge mapping (no authoritative schema available)
    # - lab_tests & risk_factors connect to diseases as "associated_with"
    # - treatments connect to diseases as "treats"
    # - contraindications connect to diseases as "contraindicates"
    for lab in lab_tests:
        for disease in diseases:
            G.add_edge(lab, disease, kind="associated_with")

    for factor in risk_factors:
        for disease in diseases:
            G.add_edge(factor, disease, kind="associated_with")

    for treatment in treatments:
        for disease in diseases:
            G.add_edge(treatment, disease, kind="treats")

    for contra in contraindications:
        for disease in diseases:
            G.add_edge(contra, disease, kind="contraindicates")

    # Drug interaction nodes (optional)
    drug_interactions = entities.get("drug_interactions", []) or []
    for inter in drug_interactions:
        # allow both string name or dict payload
        if isinstance(inter, str):
            inter_obj = {"name": inter, "drugs": []}
        else:
            inter_obj = inter if isinstance(inter, dict) else {}
        name = str(inter_obj.get("name") or inter_obj.get("interaction") or "").strip()
        if not name:
            continue

        inter_node = f"Interaction: {name}"
        severity = str(inter_obj.get("severity") or "").strip()
        G.add_node(inter_node, kind="drug_interaction", severity=severity)

        drugs = inter_obj.get("drugs") or []
        for d in drugs:
            d_str = str(d).strip()
            if not d_str:
                continue
            if not G.has_node(d_str):
                G.add_node(d_str, kind="medication")
            # connect to the interaction node
            G.add_edge(d_str, inter_node, kind="interacts")

        # connect interaction to contraindications if provided
        evidence = inter_obj.get("evidence")
        recommendation = inter_obj.get("recommendation")
        if evidence or recommendation:
            # store for tooltips (networkx node attrs)
            G.nodes[inter_node]["evidence"] = evidence
            G.nodes[inter_node]["recommendation"] = recommendation

    # Optional explicit relationships
    relationships = entities.get("relationships", []) or []
    for rel in relationships:
        if not isinstance(rel, dict):
            continue
        source = rel.get("source")
        target = rel.get("target")
        kind = rel.get("kind") or "associated_with"
        if not source or not target:
            continue
        # ensure nodes exist; default kind=other
        if not G.has_node(source):
            G.add_node(source, kind="other")
        if not G.has_node(target):
            G.add_node(target, kind="other")
        G.add_edge(source, target, kind=kind)

    return G


def _kind_color(kind: str) -> str:
    palette = {
        "disease": "#ef4444",
        "symptom": "#f97316",
        "medication": "#2563eb",
        "lab_test": "#0ea5e9",
        "risk_factor": "#7c3aed",
        "treatment": "#10b981",
        "contraindication": "#dc2626",
        "drug_interaction": "#f59e0b",
        "other": "#64748b",
    }
    return palette.get(kind, palette["other"])


def _render_graph_document(graph) -> str:
    import networkx as nx

    nodes = list(graph.nodes(data=True))
    if not nodes:
        return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Knowledge Graph</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      margin: 0;
      padding: 2rem;
      color: #1f2937;
      background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    }
    .empty-state {
      border: 1px dashed #cbd5e1;
      border-radius: 16px;
      padding: 2rem;
      background: #fff;
    }
  </style>
</head>
<body>
  <div class="empty-state">
    <h2 style="margin-top: 0;">Knowledge Graph</h2>
    <p>No graph data is available for the extracted entities.</p>
  </div>
</body>
</html>
"""

    positions = nx.spring_layout(graph, seed=42)
    width = 1200
    height = 700
    margin_x = 110
    margin_y = 90

    xs = [pos[0] for pos in positions.values()]
    ys = [pos[1] for pos in positions.values()]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)

    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    def project_x(value: float) -> float:
        return margin_x + ((value - min_x) / span_x) * (width - (2 * margin_x))

    def project_y(value: float) -> float:
        return margin_y + ((value - min_y) / span_y) * (height - (2 * margin_y))

    edge_parts = []
    for source, target, data in graph.edges(data=True):
        source_x, source_y = positions[source]
        target_x, target_y = positions[target]
        edge_kind = data.get("kind", "other")
        color = "#f97316" if edge_kind == "indicates" else "#2563eb"
        dash = "6 6" if edge_kind == "indicates" else "0"
        sx = project_x(source_x)
        sy = project_y(source_y)
        tx = project_x(target_x)
        ty = project_y(target_y)
        mx = (sx + tx) / 2
        my = (sy + ty) / 2
        edge_parts.append(
            f"""
            <g class="edge" data-source="{escape(str(source))}" data-target="{escape(str(target))}" data-edge-kind="{escape(str(edge_kind))}">
              <line x1="{sx:.2f}" y1="{sy:.2f}" x2="{tx:.2f}" y2="{ty:.2f}"
                    stroke="{color}" stroke-width="3" stroke-linecap="round"
                    stroke-dasharray="{dash}" opacity="0.5" />
              <text x="{mx:.2f}" y="{my:.2f}" class="edge-label">{escape(edge_kind)}</text>
            </g>
            """
        )

    node_parts = []
    for node, data in nodes:
        kind = data.get("kind", "other")
        x, y = positions[node]
        sx = project_x(x)
        sy = project_y(y)
        color = _kind_color(kind)
        degree = graph.degree[node]
        radius = 26 if degree <= 1 else 30 if degree <= 3 else 34
        node_id = escape(str(node))
        node_parts.append(
            f"""
            <g class="node" data-kind="{escape(kind)}" data-node-id="{node_id}">
              <circle cx="{sx:.2f}" cy="{sy:.2f}" r="{radius}" fill="{color}" />
              <circle cx="{sx:.2f}" cy="{sy:.2f}" r="{radius + 5}" fill="none" stroke="{color}" stroke-opacity="0.18" stroke-width="8" />
              <text x="{sx:.2f}" y="{sy + 5:.2f}" class="node-label">{escape(str(node))}</text>
              <title>{escape(str(node))} ({escape(kind)})</title>
            </g>
            """
        )

    legend_items = "".join(
        f"""
        <span class="legend-item" data-kind="{escape(kind)}" data-active="true">
          <span class="legend-swatch" style="background:{color};"></span>
          {label}
        </span>
        """
        for label, kind, color in (
            ("Disease", "disease", _kind_color("disease")),
            ("Symptom", "symptom", _kind_color("symptom")),
            ("Medication", "medication", _kind_color("medication")),
            ("Lab Test", "lab_test", _kind_color("lab_test")),
            ("Risk Factor", "risk_factor", _kind_color("risk_factor")),
            ("Treatment", "treatment", _kind_color("treatment")),
            ("Contraindication", "contraindication", _kind_color("contraindication")),
            ("Drug Interaction", "drug_interaction", _kind_color("drug_interaction")),
        )
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Knowledge Graph</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #ffffff;
      --text: #111827;
      --muted: #6b7280;
      --panel: #f8fafc;
      --border: #e5e7eb;
    }}
    body {{
      margin: 0;
      padding: 20px;
      font-family: Arial, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(249, 115, 22, 0.10), transparent 35%),
        radial-gradient(circle at top right, rgba(37, 99, 235, 0.10), transparent 30%),
        linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    }}
    .wrap {{
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 18px 18px 10px;
      box-shadow: 0 18px 48px rgba(15, 23, 42, 0.08);
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }}
    h2 {{
      margin: 0;
      font-size: 26px;
      line-height: 1.2;
    }}
    .subtitle {{
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 14px;
    }}
    .legend {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }}
    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: var(--text);
      padding: 6px 10px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 999px;
      user-select: none;
      cursor: pointer;
      transition: opacity 120ms ease, transform 120ms ease;
    }}
    .legend-item:hover {{
      transform: translateY(-1px);
    }}
    .legend-item[data-active="false"] {{
      opacity: 0.45;
    }}
    .legend-swatch {{
      width: 12px;
      height: 12px;
      border-radius: 999px;
      display: inline-block;
    }}
    .stats {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin: 10px 0 14px;
    }}
    .stat {{
      padding: 8px 12px;
      border-radius: 12px;
      background: var(--panel);
      border: 1px solid var(--border);
      font-size: 13px;
      color: var(--muted);
    }}
    .stat strong {{
      color: var(--text);
    }}
    svg {{
      width: 100%;
      height: auto;
      min-height: 520px;
      display: block;
      overflow: visible;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.98), rgba(248,250,252,0.94));
      border: 1px solid var(--border);
      border-radius: 18px;
    }}
    .edge-label {{
      font-size: 11px;
      fill: #475569;
      paint-order: stroke;
      stroke: rgba(255, 255, 255, 0.9);
      stroke-width: 3px;
      stroke-linejoin: round;
      text-anchor: middle;
      dominant-baseline: middle;
    }}
    .node-label {{
      font-size: 12px;
      fill: #ffffff;
      font-weight: 700;
      text-anchor: middle;
      dominant-baseline: middle;
      paint-order: stroke;
      stroke: rgba(0, 0, 0, 0.22);
      stroke-width: 2px;
      stroke-linejoin: round;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h2>Knowledge Graph</h2>
        <p class="subtitle">Extracted clinical entities and their relationships</p>
      </div>
      <div class="legend" id="legend">{legend_items}</div>
    </div>
    <div class="stats">
      <div class="stat"><strong>{graph.number_of_nodes()}</strong> nodes</div>
      <div class="stat"><strong>{graph.number_of_edges()}</strong> edges</div>
    </div>
    <svg id="graph" viewBox="0 0 {width} {height}" role="img" aria-label="Clinical knowledge graph">
      {''.join(edge_parts)}
      {''.join(node_parts)}
    </svg>
  </div>

  <script>
    const legend = document.getElementById('legend');
    const svg = document.getElementById('graph');
    const items = Array.from(legend.querySelectorAll('.legend-item'));

    function refreshEdgesForHiddenKinds() {{
      // Determine hidden nodes
      const hidden = new Set(
        Array.from(svg.querySelectorAll('g.node'))
          .filter(n => n.style.display === 'none')
          .map(n => n.getAttribute('data-node-id'))
      );

      // Toggle edges (wrap <g class="edge">)
      Array.from(svg.querySelectorAll('g.edge')).forEach(e => {{
        const s = e.getAttribute('data-source');
        const t = e.getAttribute('data-target');
        const shouldHide = hidden.has(s) || hidden.has(t);
        e.style.display = shouldHide ? 'none' : '';
      }});
    }}

    function setKindActive(kind, active) {{
      const nodes = svg.querySelectorAll(`g.node[data-kind="${kind}"]`);
      nodes.forEach(n => {{ n.style.display = active ? '' : 'none'; }});
      refreshEdgesForHiddenKinds();
    }}

    items.forEach(it => {{
      it.dataset.active = 'true';
      it.addEventListener('click', () => {{
        const kind = it.getAttribute('data-kind');
        const currentlyActive = !(it.dataset.active === 'false');
        const nextActive = !currentlyActive;
        it.dataset.active = String(!nextActive); // false when hiding
        setKindActive(kind, nextActive);
      }});
    }});

    // initial
    items.forEach(it => {{
      const kind = it.getAttribute('data-kind');
      setKindActive(kind, true);
    }});
  </script>
</body>
</html>
"""


def save_graph_html(graph, output_path: str = "knowledge_graph.html") -> str:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    html = _render_graph_document(graph)
    path.write_text(html, encoding="utf-8")
    return str(path)

