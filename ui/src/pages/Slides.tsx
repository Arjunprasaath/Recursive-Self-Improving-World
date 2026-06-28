import React, { useState } from "react";

// ── Pixel theme palette (matches the RSIW UI) ────────────────────────────────

const PX = {
  bg:     "#f0ece0",
  paper:  "#faf8f2",
  border: "#c8bfa0",
  ink:    "#1a1207",
  muted:  "#7a6e58",
  grid:   "#e0dace",
  blue:   "#1a5cff",
  cyan:   "#00c8d4",
  green:  "#00b86e",
  yellow: "#f5c400",
  orange: "#ff7043",
  red:    "#e8003a",
  purple: "#9000d4",
};

const shadow      = `3px 3px 0 0 ${PX.ink}`;
const shadowSm    = `2px 2px 0 0 ${PX.ink}`;
const shadowBlue  = `3px 3px 0 0 ${PX.blue}`;
const shadowGreen = `3px 3px 0 0 ${PX.green}`;

// ── Pixel primitives ─────────────────────────────────────────────────────────

type BoxColor = "ink" | "blue" | "green" | "yellow" | "red" | "purple" | "muted" | "cyan";

const BOX_COLORS: Record<BoxColor, { border: string; shadow: string }> = {
  ink:    { border: PX.ink,    shadow },
  blue:   { border: PX.blue,  shadow: shadowBlue },
  green:  { border: PX.green, shadow: shadowGreen },
  yellow: { border: PX.yellow, shadow: `3px 3px 0 0 ${PX.yellow}` },
  red:    { border: PX.red,   shadow: `3px 3px 0 0 ${PX.red}` },
  purple: { border: PX.purple, shadow: `3px 3px 0 0 ${PX.purple}` },
  muted:  { border: PX.border, shadow: `2px 2px 0 0 ${PX.border}` },
  cyan:   { border: PX.cyan,  shadow: `3px 3px 0 0 ${PX.cyan}` },
};

function PxBox({
  children,
  color = "ink",
  style = {},
}: {
  children: React.ReactNode;
  color?: BoxColor;
  style?: React.CSSProperties;
}) {
  const c = BOX_COLORS[color];
  return (
    <div
      style={{
        border: `3px solid ${c.border}`,
        boxShadow: c.shadow,
        background: PX.paper,
        ...style,
      }}
    >
      {children}
    </div>
  );
}

function PxTag({
  children,
  color = "ink",
}: {
  children: React.ReactNode;
  color?: BoxColor | "bg";
}) {
  const bg =
    color === "blue"   ? PX.blue
    : color === "green"  ? PX.green
    : color === "yellow" ? PX.yellow
    : color === "red"    ? PX.red
    : color === "purple" ? PX.purple
    : color === "cyan"   ? PX.cyan
    : color === "bg"     ? PX.bg
    : PX.paper;
  const fg =
    color === "yellow" || color === "bg" ? PX.ink
    : color === "muted" ? PX.muted
    : color === "ink"   ? PX.ink
    : "#fff";

  return (
    <span
      style={{
        display: "inline-block",
        background: bg,
        color: fg,
        border: `2px solid ${PX.ink}`,
        boxShadow: shadowSm,
        fontFamily: "'Share Tech Mono', monospace",
        fontSize: 16,
        padding: "3px 10px",
      }}
    >
      {children}
    </span>
  );
}

function PxBtn({
  children,
  onClick,
  disabled,
  color = "blue",
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  color?: "blue" | "ink";
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        border: `3px solid ${PX.ink}`,
        boxShadow: disabled ? `2px 2px 0 0 ${PX.border}` : shadow,
        background: disabled ? PX.border : color === "blue" ? PX.blue : PX.ink,
        color: disabled ? PX.muted : "#fff",
        fontFamily: "'Press Start 2P', monospace",
        fontSize: 13,
        padding: "10px 20px",
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.6 : 1,
        lineHeight: 1.4,
      }}
    >
      {children}
    </button>
  );
}

function PxLabel({ children }: { children: React.ReactNode }) {
  return (
    <div
      style={{
        fontFamily: "'Press Start 2P', monospace",
        fontSize: 12,
        color: PX.muted,
        letterSpacing: 2,
        marginBottom: 10,
        textTransform: "uppercase",
      }}
    >
      {children}
    </div>
  );
}

function PxHeading({ children, size = 1 }: { children: React.ReactNode; size?: 1 | 2 | 3 }) {
  const fs = size === 1 ? 28 : size === 2 ? 20 : 14;
  return (
    <div
      style={{
        fontFamily: "'Press Start 2P', monospace",
        fontSize: fs,
        color: PX.ink,
        lineHeight: 1.6,
        marginBottom: size === 1 ? 8 : 6,
      }}
    >
      {children}
    </div>
  );
}

function PxText({
  children,
  muted = false,
  size = 17,
  style = {},
}: {
  children: React.ReactNode;
  muted?: boolean;
  size?: number;
  style?: React.CSSProperties;
}) {
  return (
    <p
      style={{
        fontFamily: "'Share Tech Mono', monospace",
        fontSize: size,
        color: muted ? PX.muted : PX.ink,
        lineHeight: 1.7,
        margin: 0,
        ...style,
      }}
    >
      {children}
    </p>
  );
}

// ── Nav bar ──────────────────────────────────────────────────────────────────

const SLIDES = ["Title", "The Problem", "RSIW Solution", "Demo"];

function NavBar({
  slide,
  total,
  onPrev,
  onNext,
}: {
  slide: number;
  total: number;
  onPrev: () => void;
  onNext: () => void;
}) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 12,
        padding: "10px 20px",
        borderBottom: `3px solid ${PX.ink}`,
        background: PX.bg,
        backgroundImage: `repeating-linear-gradient(0deg,transparent,transparent 3px,${PX.grid}44 3px,${PX.grid}44 4px)`,
        flexShrink: 0,
      }}
    >
      <div
        style={{
          border: `3px solid ${PX.ink}`,
          boxShadow: shadowSm,
          background: PX.blue,
          color: "#fff",
          fontFamily: "'Press Start 2P', monospace",
          fontSize: 14,
          padding: "6px 10px",
        }}
      >
        RSIW
      </div>

      <div style={{ flex: 1 }} />

      <div style={{ display: "flex", gap: 6 }}>
        {SLIDES.map((name, i) => (
          <div
            key={i}
            style={{
              border: `2px solid ${i === slide ? PX.blue : PX.border}`,
              background: i === slide ? PX.blue : PX.paper,
              color: i === slide ? "#fff" : PX.muted,
              fontFamily: "'Press Start 2P', monospace",
              fontSize: 11,
              padding: "5px 10px",
              boxShadow: i === slide ? `2px 2px 0 0 ${PX.blue}` : shadowSm,
              cursor: "default",
            }}
          >
            {i + 1}. {name}
          </div>
        ))}
      </div>

      <div style={{ flex: 1 }} />

      <div style={{ display: "flex", gap: 8 }}>
        <PxBtn onClick={onPrev} disabled={slide === 0} color="ink">
          &lt; PREV
        </PxBtn>
        <PxBtn onClick={onNext} disabled={slide === total - 1}>
          NEXT &gt;
        </PxBtn>
      </div>
    </div>
  );
}

// ── Slide 1 — Title ──────────────────────────────────────────────────────────

function Slide1() {
  return (
    <div
      style={{
        flex: 1,
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: 64,
        textAlign: "center",
        background: PX.bg,
        backgroundImage: `radial-gradient(circle,${PX.border} 1px,transparent 1px)`,
        backgroundSize: "20px 20px",
      }}
    >
      <div
        style={{
          border: `2px solid ${PX.border}`,
          boxShadow: shadowSm,
          background: PX.paper,
          fontFamily: "'Press Start 2P', monospace",
          fontSize: 12,
          color: PX.muted,
          padding: "5px 16px",
          marginBottom: 32,
          letterSpacing: 2,
        }}
      >
        RESEARCH PRESENTATION
      </div>

      <div
        style={{
          fontFamily: "'Press Start 2P', monospace",
          fontSize: 32,
          color: PX.ink,
          lineHeight: 1.6,
          marginBottom: 16,
          maxWidth: 720,
        }}
      >
        Recursive Self-Improving World
      </div>

      <div
        style={{
          fontFamily: "'Press Start 2P', monospace",
          fontSize: 42,
          color: PX.blue,
          letterSpacing: 8,
          marginBottom: 32,
        }}
      >
        RSIW
      </div>

      <div style={{ width: 80, height: 3, background: PX.ink, marginBottom: 32 }} />

      <PxText style={{ maxWidth: 540, textAlign: "center", fontSize: 20 }}>
        Closing the data flywheel loop in robotics reinforcement learning
        through LLM-driven world and reward design.
      </PxText>

      <div style={{ display: "flex", gap: 12, marginTop: 48, flexWrap: "wrap", justifyContent: "center" }}>
        {[
          { label: "Gemini 2.5 Flash", color: "blue" as BoxColor },
          { label: "SAC / SB3",        color: "green" as BoxColor },
          { label: "MuJoCo",           color: "ink" as BoxColor },
        ].map((t) => (
          <div key={t.label}>
            <PxTag color={t.color}>{t.label}</PxTag>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Slide 2 — The Problem ────────────────────────────────────────────────────

function Slide2() {
  const problems = [
    {
      icon: "01",
      title: "Manual Environment Design",
      body: "Engineers hand-craft every arena, object, and terrain. A single curriculum takes hundreds of person-hours and breaks the moment the task changes.",
      color: "red" as BoxColor,
    },
    {
      icon: "02",
      title: "Sparse, Brittle Rewards",
      body: "Reward functions are written by hand and tightly coupled to a fixed environment. They fail silently when the world changes, causing reward hacking.",
      color: "red" as BoxColor,
    },
    {
      icon: "03",
      title: "No Adaptive Curriculum",
      body: "Training on a fixed difficulty plateau leads to overfit agents that fail to transfer to harder real-world conditions.",
      color: "red" as BoxColor,
    },
  ];

  const stats = [
    { value: "100s", label: "person-hours per curriculum",      color: PX.red },
    { value: "~0%",  label: "agent transfer without curriculum", color: PX.red },
    { value: "3-5x", label: "extra data vs. adaptive training",  color: PX.yellow },
  ];

  return (
    <div style={{ flex: 1, padding: "32px 40px", background: PX.bg, display: "flex", flexDirection: "column", gap: 24, overflow: "auto" }}>
      <div>
        <PxHeading size={2}>The Data Collection Problem in RL</PxHeading>
        <PxText muted>Why robotics RL is still bottlenecked by human authorship — not compute.</PxText>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 20, alignItems: "start" }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {problems.map((p) => (
            <div key={p.icon}>
              <PxBox color={p.color} style={{ padding: 16 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                  <div
                    style={{
                      background: PX.red,
                      color: "#fff",
                      fontFamily: "'Press Start 2P', monospace",
                      fontSize: 13,
                      padding: "4px 10px",
                      border: `2px solid ${PX.ink}`,
                    }}
                  >
                    {p.icon}
                  </div>
                  <div
                    style={{
                      fontFamily: "'Press Start 2P', monospace",
                      fontSize: 14,
                      color: PX.ink,
                      lineHeight: 1.6,
                    }}
                  >
                    {p.title}
                  </div>
                </div>
                <PxText size={14}>{p.body}</PxText>
              </PxBox>
            </div>
          ))}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <PxBox color="ink" style={{ padding: 20 }}>
            <PxLabel>COST OF THE STATUS QUO</PxLabel>
            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              {stats.map((s) => (
                <div key={s.label}>
                  <div
                    style={{
                      fontFamily: "'Press Start 2P', monospace",
                      fontSize: 32,
                      color: s.color,
                      marginBottom: 4,
                    }}
                  >
                    {s.value}
                  </div>
                  <PxText muted size={14}>{s.label}</PxText>
                </div>
              ))}
            </div>
          </PxBox>

          <PxBox color="muted" style={{ padding: 16 }}>
            <div
              style={{
                fontFamily: "'Press Start 2P', monospace",
                fontSize: 14,
                color: PX.ink,
                marginBottom: 8,
                lineHeight: 1.6,
              }}
            >
              Why not just scale data collection?
            </div>
            <PxText size={14}>
              Real-world robot data costs $200–$2,000/hr. Sim-to-real transfer fails
              without a designed curriculum. The bottleneck is human authorship of
              environments and rewards — not compute.
            </PxText>
          </PxBox>
        </div>
      </div>

      <div
        style={{
          border: `3px solid ${PX.yellow}`,
          boxShadow: `3px 3px 0 0 ${PX.yellow}`,
          background: PX.paper,
          padding: "14px 20px",
          display: "flex",
          alignItems: "center",
          gap: 16,
        }}
      >
        <div style={{ fontFamily: "'Press Start 2P', monospace", fontSize: 22, color: PX.yellow, flexShrink: 0 }}>
          ▲
        </div>
        <PxText>
          <strong style={{ fontFamily: "'Press Start 2P', monospace", fontSize: 14, color: PX.ink }}>
            Core insight:{" "}
          </strong>
          The bottleneck is not compute — it is environment and reward authorship.
        </PxText>
      </div>
    </div>
  );
}

// ── Slide 3 — RSIW Solution ───────────────────────────────────────────────────

// Hardcoded layout for the 4-node horizontal DAG (replaces computeDAGLayout).
const NW = 160;
const NH = 72;

const DAG_NODE_IDS = ["world_design", "reward_design", "policy", "evaluator"];

function computeFixedLayout() {
  const padding = 28;
  const rankGap = 72;
  const nodes = DAG_NODE_IDS.map((id, i) => ({
    id,
    x: padding + i * (NW + rankGap),
    y: padding,
  }));
  const w = padding + DAG_NODE_IDS.length * NW + (DAG_NODE_IDS.length - 1) * rankGap + padding;
  const h = padding + NH + padding;

  const cy = (n: { y: number }) => n.y;

  const forwardEdges = [
    { from: "world_design",  to: "reward_design" },
    { from: "reward_design", to: "policy" },
    { from: "policy",        to: "evaluator" },
  ].map(({ from, to }) => {
    const src = nodes.find((n) => n.id === from)!;
    const tgt = nodes.find((n) => n.id === to)!;
    return {
      from,
      to,
      sourceX: src.x + NW,
      sourceY: cy(src) + NH / 2,
      targetX: tgt.x,
      targetY: cy(tgt) + NH / 2,
      isBackEdge: false,
    };
  });

  const evaluatorNode = nodes.find((n) => n.id === "evaluator")!;
  const worldNode     = nodes.find((n) => n.id === "world_design")!;
  // Back edge arcs ABOVE the nodes: top-center of evaluator → up → left → down into top-center of world design
  const backEdge = {
    from: "evaluator",
    to: "world_design",
    sourceX: evaluatorNode.x + NW / 2,
    sourceY: evaluatorNode.y,            // top of evaluator
    targetX: worldNode.x + NW / 2,
    targetY: worldNode.y,                // top of world design
    isBackEdge: true,
  };

  return { width: w, height: h, nodes, edges: [...forwardEdges, backEdge] };
}

const NODE_LABELS: Record<string, { title: string; sub: string; color: string }> = {
  world_design:  { title: "World Design",    sub: "Gemini",           color: PX.blue },
  reward_design: { title: "Reward Design",   sub: "Gemini",           color: PX.purple },
  policy:        { title: "Policy Training", sub: "SAC + MuJoCo",     color: PX.green },
  evaluator:     { title: "Evaluator",       sub: "Gemini + Metrics", color: PX.orange },
};

const EDGE_LABELS: Record<string, string> = {
  "world_design->reward_design": "terrain spec",
  "reward_design->policy":       "reward fn",
  "policy->evaluator":           "trajectories",
  "evaluator->world_design":     "harder / easier",
};

const ARC_ABOVE = 44; // how many px above the nodes the back-edge arc rises

function LoopDiagram() {
  const layout = computeFixedLayout();
  // viewBox shifted up by ARC_ABOVE to show the arc label, total height = nodes + arc space below (small)
  const vbTop = -(ARC_ABOVE + 20);
  const vbH   = layout.height - vbTop + 16;

  return (
    <svg width="100%" viewBox={`0 ${vbTop} ${layout.width} ${vbH}`} style={{ overflow: "visible" }}>
      <defs>
        <marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
          <path d="M0,0 L0,6 L8,3 z" fill={PX.ink} />
        </marker>
        <marker id="arr-back" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
          <path d="M0,0 L0,6 L8,3 z" fill={PX.blue} />
        </marker>
      </defs>

      {layout.edges.map((e) => {
        const key = `${e.from}->${e.to}`;
        const label = EDGE_LABELS[key] ?? "";

        if (e.isBackEdge) {
          // Arc rises above the nodes
          const arcY = e.sourceY - ARC_ABOVE;
          const d = `M ${e.sourceX} ${e.sourceY} L ${e.sourceX} ${arcY} L ${e.targetX} ${arcY} L ${e.targetX} ${e.targetY}`;
          const midX = (e.sourceX + e.targetX) / 2;
          return (
            <g key={key}>
              <path d={d} fill="none" stroke={PX.blue} strokeWidth={2} strokeDasharray="6 3" markerEnd="url(#arr-back)" />
              <rect x={midX - 44} y={arcY - 16} width={88} height={14} fill={PX.paper} stroke={PX.blue} strokeWidth={1} />
              <text x={midX} y={arcY - 5} textAnchor="middle" fontSize={8} fill={PX.blue} fontFamily="'Share Tech Mono',monospace" fontWeight={600}>
                {label}
              </text>
            </g>
          );
        }

        const midX = (e.sourceX + e.targetX) / 2;
        const midY = (e.sourceY + e.targetY) / 2;
        return (
          <g key={key}>
            <line x1={e.sourceX} y1={e.sourceY} x2={e.targetX - 6} y2={e.targetY} stroke={PX.ink} strokeWidth={2} markerEnd="url(#arr)" />
            <rect x={midX - 36} y={midY - 20} width={72} height={12} fill={PX.bg} stroke={PX.border} strokeWidth={1} />
            <text x={midX} y={midY - 11} textAnchor="middle" fontSize={8} fill={PX.muted} fontFamily="'Share Tech Mono',monospace">
              {label}
            </text>
          </g>
        );
      })}

      {layout.nodes.map((n) => {
        const lbl = NODE_LABELS[n.id];
        const words = lbl.title.split(" ");
        const line1 = words[0];
        const line2 = words.slice(1).join(" ");
        const cx = n.x + NW / 2;
        return (
          <g key={n.id}>
            <rect x={n.x + 3} y={n.y + 3} width={NW} height={NH} fill={PX.ink} />
            <rect x={n.x} y={n.y} width={NW} height={NH} fill={PX.paper} stroke={lbl.color} strokeWidth={3} />
            <rect x={n.x} y={n.y} width={NW} height={8} fill={lbl.color} />
            <text x={cx} y={n.y + 26} textAnchor="middle" fontSize={10} fontWeight={700} fill={PX.ink} fontFamily="'Press Start 2P',monospace">
              {line1}
            </text>
            {line2 && (
              <text x={cx} y={n.y + 40} textAnchor="middle" fontSize={10} fontWeight={700} fill={PX.ink} fontFamily="'Press Start 2P',monospace">
                {line2}
              </text>
            )}
            <text x={cx} y={n.y + 58} textAnchor="middle" fontSize={11} fill={PX.muted} fontFamily="'Share Tech Mono',monospace">
              {lbl.sub}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function Slide3() {
  const steps = [
    { label: "1. World Design",     text: "Gemini generates MuJoCo terrain spec, success criteria, and curriculum goals — no human authorship.", color: PX.blue },
    { label: "2. Reward Design",    text: "Gemini writes compute_reward(obs, info) tailored to the world. AST-validated before use.", color: PX.purple },
    { label: "3. Policy Training",  text: "SAC trains for 30k steps inside MuJoCo. Best checkpoint saved and carried forward to next generation.", color: PX.green },
    { label: "4. Evaluate & Adapt", text: "MuJoCo rollouts scored by simulator. Gemini reviews video frames. Curriculum manager promotes or rolls back.", color: PX.orange },
  ];

  return (
    <div style={{ flex: 1, padding: "28px 40px", background: PX.bg, display: "flex", flexDirection: "column", gap: 20, overflow: "auto" }}>
      <div>
        <PxHeading size={2}>How RSIW Solves It</PxHeading>
        <PxText muted>A fully automated loop — Gemini designs, SAC trains in MuJoCo, metrics decide the next world.</PxText>
      </div>

      <div
        style={{
          border: `3px solid ${PX.ink}`,
          boxShadow: shadow,
          background: PX.paper,
          padding: "16px 12px 8px",
          backgroundImage: `radial-gradient(circle,${PX.border} 1px,transparent 1px)`,
          backgroundSize: "16px 16px",
        }}
      >
        <PxLabel>SELF-IMPROVING LOOP</PxLabel>
        <LoopDiagram />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        {steps.map((s) => (
          <div
            key={s.label}
            style={{
              border: `2px solid ${PX.border}`,
              boxShadow: shadowSm,
              background: PX.paper,
              padding: "12px 16px",
              borderLeft: `4px solid ${s.color}`,
            }}
          >
            <div
              style={{
                fontFamily: "'Press Start 2P', monospace",
                fontSize: 12,
                color: s.color,
                marginBottom: 6,
                lineHeight: 1.6,
              }}
            >
              {s.label}
            </div>
            <PxText size={14}>{s.text}</PxText>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Slide 4 — Demo ───────────────────────────────────────────────────────────

function Slide4() {
  const steps = [
    { n: "01", title: "Start the server",    detail: "rsiw-ui  —  FastAPI + WebSocket on :8000" },
    { n: "02", title: "Click Start Run",     detail: "POST /api/run starts the pipeline in a background thread" },
    { n: "03", title: "Watch phases stream", detail: "World → Reward → MuJoCo Training → Evaluation, all live" },
    { n: "04", title: "Videos appear",       detail: "Top 2 MuJoCo episodes by reward, auto-filtered to clips > 2s" },
    { n: "05", title: "Next generation",     detail: "Curriculum manager promotes or rolls back difficulty automatically" },
  ];

  const techRows: [string, string, string][] = [
    ["World & Reward", "Gemini 2.5 Flash",       "Vertex AI or AI Studio"],
    ["RL Algorithm",   "SAC (Stable-Baselines3)", "30k steps · batch 4096 · GPU"],
    ["Simulator",      "MuJoCo + Gymnasium",      "HalfCheetah-v5"],
    ["Pipeline UI",    "React + Vite + Tailwind",  "Pixel theme, real-time flow"],
    ["Backend",        "FastAPI + WebSocket",      "Event bus → live streaming"],
  ];

  return (
    <div style={{ flex: 1, padding: "28px 40px", background: PX.bg, display: "flex", flexDirection: "column", gap: 24, overflow: "auto" }}>
      <div>
        <PxHeading size={2}>Live Demo</PxHeading>
        <PxText muted>A real end-to-end run: Gemini designs the world, SAC trains in MuJoCo, videos play.</PxText>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24, alignItems: "start" }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <PxLabel>DEMO WALKTHROUGH</PxLabel>
          {steps.map((s) => (
            <div
              key={s.n}
              style={{ display: "flex", gap: 12, alignItems: "flex-start", padding: "10px 0", borderBottom: `1px solid ${PX.grid}` }}
            >
              <div
                style={{
                  border: `2px solid ${PX.ink}`,
                  boxShadow: shadowSm,
                  background: PX.blue,
                  color: "#fff",
                  fontFamily: "'Press Start 2P', monospace",
                  fontSize: 12,
                  padding: "6px 10px",
                  flexShrink: 0,
                  lineHeight: 1,
                }}
              >
                {s.n}
              </div>
              <div>
                <div
                  style={{
                    fontFamily: "'Press Start 2P', monospace",
                    fontSize: 13,
                    color: PX.ink,
                    marginBottom: 4,
                    lineHeight: 1.6,
                  }}
                >
                  {s.title}
                </div>
                <PxText muted size={14}>{s.detail}</PxText>
              </div>
            </div>
          ))}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <PxLabel>TECH STACK</PxLabel>
          <div style={{ border: `3px solid ${PX.ink}`, boxShadow: shadow }}>
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1.2fr 1.3fr",
                background: PX.ink,
                padding: "10px 14px",
              }}
            >
              {["Role", "Component", "Detail"].map((h) => (
                <div
                  key={h}
                  style={{ fontFamily: "'Press Start 2P', monospace", fontSize: 12, color: "#fff" }}
                >
                  {h}
                </div>
              ))}
            </div>
            {techRows.map(([role, comp, detail], i) => (
              <div
                key={role}
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1.2fr 1.3fr",
                  padding: "10px 14px",
                  borderTop: `1px solid ${PX.border}`,
                  background: i % 2 === 0 ? PX.paper : PX.bg,
                  gap: 4,
                }}
              >
                <PxText size={13} style={{ color: PX.blue }}>{role}</PxText>
                <PxText size={13}>{comp}</PxText>
                <PxText size={12} muted>{detail}</PxText>
              </div>
            ))}
          </div>

          <div
            style={{
              border: `3px solid ${PX.green}`,
              boxShadow: shadowGreen,
              background: PX.paper,
              padding: "14px 18px",
            }}
          >
            <div
              style={{
                fontFamily: "'Press Start 2P', monospace",
                fontSize: 12,
                color: PX.green,
                marginBottom: 8,
              }}
            >
              ■ WHAT MAKES THIS UNIQUE
            </div>
            <PxText size={14}>
              Every world, reward function, and curriculum decision is generated at runtime.
              Zero hand-authored environments. The agent improves its own training distribution.
            </PxText>
          </div>
        </div>
      </div>
    </div>
  );
}

// ── Root ─────────────────────────────────────────────────────────────────────

export default function RSIWSlides() {
  const [slide, setSlide] = useState(0);

  const prev = () => setSlide((s) => Math.max(0, s - 1));
  const next = () => setSlide((s) => Math.min(SLIDES.length - 1, s + 1));

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100vh",
        background: PX.bg,
        fontFamily: "'Share Tech Mono', monospace",
        overflow: "hidden",
      }}
    >
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Share+Tech+Mono&display=swap');
        * { box-sizing: border-box; }
        body { margin: 0; }
      `}</style>

      <NavBar slide={slide} total={SLIDES.length} onPrev={prev} onNext={next} />

      <div style={{ flex: 1, overflowY: "auto", display: "flex", flexDirection: "column" }}>
        {slide === 0 && <Slide1 />}
        {slide === 1 && <Slide2 />}
        {slide === 2 && <Slide3 />}
        {slide === 3 && <Slide4 />}
      </div>

      <div
        style={{
          padding: "8px 20px",
          borderTop: `3px solid ${PX.ink}`,
          background: PX.bg,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <div style={{ fontFamily: "'Press Start 2P', monospace", fontSize: 11, color: PX.muted }}>
          RECURSIVE SELF-IMPROVING WORLD
        </div>
        <div style={{ fontFamily: "'Press Start 2P', monospace", fontSize: 11, color: PX.muted }}>
          {slide + 1} / {SLIDES.length}
        </div>
      </div>
    </div>
  );
}
