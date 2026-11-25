"""Génération d'une animation vidéo intuitive et pédagogique pour expliquer DOA-PVO."""

from __future__ import annotations

import math
from pathlib import Path
import matplotlib.animation as anim
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from run_experiments import (
    DRONE_RADIUS,
    DT,
    GOAL_TOLERANCE,
    MAX_SPEED,
    OBSTACLE_RADIUS,
    SAFETY_MARGIN,
    SCENARIOS,
    MovingObstacle,
    Scenario,
    choose_velocity,
    obstacle_observations,
)


def record_simulation(scenario: Scenario, method: str, max_time: float = 12.0) -> list[dict]:
    """Exécute une simulation pas à pas et enregistre l'état complet à chaque instant."""
    predictive = (method == "DOA-PVO")
    position = scenario.start.astype(float).copy()
    velocity = np.zeros(2)
    path = [position.copy()]
    clearances: list[float] = []
    
    frames_data: list[dict] = []
    steps = int(max_time / DT)
    
    for step in range(steps):
        t = step * DT
        observations = obstacle_observations(scenario, t)
        velocity = choose_velocity(position, velocity, scenario, t, predictive, observations)
        position = position + velocity * DT
        
        # Positions réelles des obstacles
        current_obs_positions = [obs.position(t) for obs in scenario.obstacles]
        
        # Distance minimale réelle
        dist_to_obs = [
            float(np.linalg.norm(position - obs_pos) - (DRONE_RADIUS + OBSTACLE_RADIUS))
            for obs_pos in current_obs_positions
        ]
        min_clearance_now = min(dist_to_obs) if dist_to_obs else 99.0
        clearances.append(min_clearance_now)
        path.append(position.copy())
        
        # Prédictions (uniquement calculées et affichées pour DOA-PVO)
        predictions = []
        if predictive:
            for current_measurement, estimated_vel in observations:
                horizon_pts = [
                    current_measurement + estimated_vel * tau
                    for tau in [0.4, 0.8, 1.2, 1.6, 2.0]
                ]
                predictions.append({
                    "measured": current_measurement,
                    "velocity": estimated_vel,
                    "points": horizon_pts,
                })
        
        frames_data.append({
            "step": step,
            "t": t,
            "drone_pos": position.copy(),
            "drone_vel": velocity.copy(),
            "path": np.array(path),
            "obstacles": current_obs_positions,
            "predictions": predictions,
            "current_clearance": min_clearance_now,
            "min_clearance_so_far": min(clearances),
            "distance_travelled": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            "reached": np.linalg.norm(scenario.goal - position) <= GOAL_TOLERANCE,
            "collision": min_clearance_now < 0,
        })
        
        if np.linalg.norm(scenario.goal - position) <= GOAL_TOLERANCE or min_clearance_now < 0:
            break
            
    return frames_data


def create_explanation_animation(
    scenario_index: int = 0,
    fps: int = 14,
    output_gif: Path | None = None,
    output_html: Path | None = None,
) -> None:
    """Crée une animation comparative côte-à-côte (Reactive vs DOA-PVO) avec télémétrie pédagogique."""
    scenario = SCENARIOS[scenario_index]
    print(f"Enregistrement de la simulation pour le scénario : '{scenario.name}'...")
    
    rec_reactive = record_simulation(scenario, "Reactive")
    rec_doapvo = record_simulation(scenario, "DOA-PVO")
    
    # Aligner le nombre d'images (geler la dernière frame de celui qui termine plus tôt)
    max_frames = max(len(rec_reactive), len(rec_doapvo))
    
    def get_frame(rec: list[dict], idx: int) -> dict:
        return rec[min(idx, len(rec) - 1)]

    # Style global épuré et moderne
    plt.style.use("default")
    fig = plt.figure(figsize=(15.5, 7.8), dpi=100)
    fig.patch.set_facecolor("#0f172a")  # Fond sombre élégant (slate-900)

    # Grille : 2 sous-graphes principaux + cartouches inférieurs
    gs = fig.add_gridspec(2, 2, height_ratios=[4.5, 1.0], hspace=0.28, wspace=0.12)
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_info_left = fig.add_subplot(gs[1, 0])
    ax_info_right = fig.add_subplot(gs[1, 1])

    for ax in [ax_info_left, ax_info_right]:
        ax.axis("off")

    # Pré-calcul des trajectoires globales de référence des obstacles
    time_pts = np.arange(0, 12.0, 0.05)
    obs_trajs = []
    for obs in scenario.obstacles:
        pts = np.array([obs.position(t) for t in time_pts])
        obs_trajs.append(pts)

    def setup_panel(ax: plt.Axes, title: str, subtitle: str, badge_color: str):
        ax.set_facecolor("#1e293b")  # slate-800
        ax.set_xlim(-0.8, 10.8)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.grid(True, color="#334155", linestyle="--", linewidth=0.7, alpha=0.6)
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#475569")

        # Tracer les lignes de passage des obstacles
        for pts in obs_trajs:
            ax.plot(pts[:, 0], pts[:, 1], color="#64748b", linestyle=":", linewidth=1.2, alpha=0.5, zorder=1)

        # Départ et But
        ax.scatter(*scenario.start, c="#10b981", s=90, zorder=4, edgecolors="white", linewidth=1.2, label="Départ (0,0)")
        ax.scatter(*scenario.goal, c="#ec4899", marker="*", s=210, zorder=4, edgecolors="white", linewidth=1.2, label="Cible (10,0)")

        # En-tête
        ax.text(0.03, 0.94, title, transform=ax.transAxes, color="white", fontsize=13, weight="bold", va="top")
        ax.text(0.03, 0.86, subtitle, transform=ax.transAxes, color="#cbd5e1", fontsize=9.5, va="top")
        
        # Badge de statut
        badge = ax.text(
            0.97, 0.94, "EN ATTENTE", transform=ax.transAxes, color="white",
            fontsize=8.5, weight="bold", ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor="none", alpha=0.9)
        )
        return badge

    badge_l = setup_panel(
        ax_left,
        "Baseline Réactive",
        "Perception instantanée uniquement (Pas d'anticipation)",
        "#d97706"
    )
    badge_r = setup_panel(
        ax_right,
        "DOA-PVO (Prédictif)",
        "Extrapolation linéaire de vitesse à horizon 2.0 s",
        "#2563eb"
    )

    # Titre général
    fig.suptitle(
        f"Comparaison Dynamique : {scenario.name}  |  Liang et al. (2026)",
        fontsize=16, color="#f8fafc", weight="bold", y=0.98
    )

    # Objets graphiques dynamiques
    # --- Gauche (Réactif) ---
    line_trail_l, = ax_left.plot([], [], color="#fb923c", linestyle="--", linewidth=2.4, zorder=3)
    drone_circle_l = patches.Circle((0, 0), DRONE_RADIUS, facecolor="#f97316", edgecolor="white", linewidth=1.5, zorder=5)
    bubble_l = patches.Circle((0, 0), DRONE_RADIUS + OBSTACLE_RADIUS + SAFETY_MARGIN, facecolor="#f97316", alpha=0.18, edgecolor="#fdba74", linestyle="--", zorder=4)
    ax_left.add_patch(drone_circle_l)
    ax_left.add_patch(bubble_l)

    obs_patches_l = []
    for _ in scenario.obstacles:
        p = patches.Circle((0, 0), OBSTACLE_RADIUS, facecolor="#ef4444", edgecolor="white", linewidth=1.5, zorder=5)
        ax_left.add_patch(p)
        obs_patches_l.append(p)

    # --- Droite (DOA-PVO) ---
    line_trail_r, = ax_right.plot([], [], color="#38bdf8", linestyle="-", linewidth=2.6, zorder=3)
    drone_circle_r = patches.Circle((0, 0), DRONE_RADIUS, facecolor="#0284c7", edgecolor="white", linewidth=1.5, zorder=5)
    bubble_r = patches.Circle((0, 0), DRONE_RADIUS + OBSTACLE_RADIUS + SAFETY_MARGIN, facecolor="#0284c7", alpha=0.18, edgecolor="#7dd3fc", linestyle="--", zorder=4)
    ax_right.add_patch(drone_circle_r)
    ax_right.add_patch(bubble_r)

    obs_patches_r = []
    pred_artists_r: list[patches.Circle] = []
    for _ in scenario.obstacles:
        p = patches.Circle((0, 0), OBSTACLE_RADIUS, facecolor="#ef4444", edgecolor="white", linewidth=1.5, zorder=5)
        ax_right.add_patch(p)
        obs_patches_r.append(p)
        # 5 cercles de prédiction par obstacle
        for _ in range(5):
            pred_c = patches.Circle((0, 0), OBSTACLE_RADIUS * 0.85, facecolor="#38bdf8", alpha=0.25, edgecolor="#0ea5e9", linestyle=":", zorder=3)
            ax_right.add_patch(pred_c)
            pred_artists_r.append(pred_c)

    # Textes de télémétrie inférieurs
    txt_info_l = ax_info_left.text(
        0.05, 0.5, "", color="#f1f5f9", fontsize=10.5, family="monospace", va="center"
    )
    txt_info_r = ax_info_right.text(
        0.05, 0.5, "", color="#f1f5f9", fontsize=10.5, family="monospace", va="center"
    )

    # Animation
    total_frames = max_frames + 20  # Ajout de 20 frames de pause finale pour analyser le résultat

    def update(frame_idx: int):
        sim_idx = min(frame_idx, max_frames - 1)
        data_l = get_frame(rec_reactive, sim_idx)
        data_r = get_frame(rec_doapvo, sim_idx)
        
        current_time = max(data_l["t"], data_r["t"])

        # 1. Mise à jour Réactif
        pos_l = data_l["drone_pos"]
        drone_circle_l.center = (pos_l[0], pos_l[1])
        bubble_l.center = (pos_l[0], pos_l[1])
        line_trail_l.set_data(data_l["path"][:, 0], data_l["path"][:, 1])

        for p_obs, obs_pos in zip(obs_patches_l, data_l["obstacles"]):
            p_obs.center = (obs_pos[0], obs_pos[1])

        # Couleur de la bulle selon proximité
        c_l = data_l["current_clearance"]
        if c_l < 0.2:
            bubble_l.set_facecolor("#dc2626")  # rouge alerte
            bubble_l.set_alpha(0.35)
            badge_l.set_text("ZONE CRITIQUE")
            badge_l.set_bbox(dict(facecolor="#b91c1c", edgecolor="none"))
        elif c_l < 0.8:
            bubble_l.set_facecolor("#f59e0b")  # orange
            bubble_l.set_alpha(0.25)
            badge_l.set_text("RÉACTION TARDIVE")
            badge_l.set_bbox(dict(facecolor="#d97706", edgecolor="none"))
        elif data_l["reached"]:
            badge_l.set_text("OBJECTIF ATTEINT")
            badge_l.set_bbox(dict(facecolor="#059669", edgecolor="none"))
        else:
            bubble_l.set_facecolor("#f97316")
            bubble_l.set_alpha(0.18)
            badge_l.set_text("EN VOL DIRECT")
            badge_l.set_bbox(dict(facecolor="#475569", edgecolor="none"))

        # 2. Mise à jour DOA-PVO
        pos_r = data_r["drone_pos"]
        drone_circle_r.center = (pos_r[0], pos_r[1])
        bubble_r.center = (pos_r[0], pos_r[1])
        line_trail_r.set_data(data_r["path"][:, 0], data_r["path"][:, 1])

        for p_obs, obs_pos in zip(obs_patches_r, data_r["obstacles"]):
            p_obs.center = (obs_pos[0], obs_pos[1])

        # Prédictions futures PVO
        pred_idx = 0
        for obs_pred in data_r["predictions"]:
            for pt in obs_pred["points"]:
                if pred_idx < len(pred_artists_r):
                    pred_artists_r[pred_idx].center = (pt[0], pt[1])
                    pred_artists_r[pred_idx].set_visible(True)
                    pred_idx += 1
        for i in range(pred_idx, len(pred_artists_r)):
            pred_artists_r[i].set_visible(False)

        c_r = data_r["current_clearance"]
        if data_r["reached"]:
            badge_r.set_text("OBJECTIF SÉCURISÉ")
            badge_r.set_bbox(dict(facecolor="#059669", edgecolor="none"))
        elif np.linalg.norm(pos_r - data_r["path"][0]) > 2.0 and abs(pos_r[1]) > 0.4:
            badge_r.set_text("ÉVITEMENT ANTICIPÉ")
            badge_r.set_bbox(dict(facecolor="#2563eb", edgecolor="none"))
        else:
            badge_r.set_text("EN VOL SÛR")
            badge_r.set_bbox(dict(facecolor="#475569", edgecolor="none"))

        # 3. Télémétries inférieures
        txt_info_l.set_text(
            f"Temps écoulé : {current_time:4.1f} s   |   Distance au but : {np.linalg.norm(scenario.goal - pos_l):4.1f} m\n"
            f"Distance obstacle : {c_l:4.2f} m   |   Marge minimale observée : {data_l['min_clearance_so_far']:4.2f} m\n"
            f"Longueur parcourue: {data_l['distance_travelled']:4.1f} m"
        )
        gain = data_r['min_clearance_so_far'] - data_l['min_clearance_so_far']
        txt_info_r.set_text(
            f"Temps écoulé : {current_time:4.1f} s   |   Distance au but : {np.linalg.norm(scenario.goal - pos_r):4.1f} m\n"
            f"Distance obstacle : {c_r:4.2f} m   |   Marge minimale observée : {data_r['min_clearance_so_far']:4.2f} m  (Gain : {gain:+.2f} m)\n"
            f"Longueur parcourue: {data_r['distance_travelled']:4.1f} m  (Détour sécuritaire : +{data_r['distance_travelled'] - data_l['distance_travelled']:+.1f} m)"
        )

        return (
            line_trail_l, drone_circle_l, bubble_l,
            line_trail_r, drone_circle_r, bubble_r,
            txt_info_l, txt_info_r,
            badge_l, badge_r,
            *obs_patches_l, *obs_patches_r, *pred_artists_r
        )

    print(f"Rendu de l'animation ({total_frames} images)...")
    anim_obj = anim.FuncAnimation(fig, update, frames=total_frames, interval=1000 // fps, blit=False)

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    # 1. Sauvegarde en GIF animé (lisible partout sans dépendance)
    gif_path = output_gif or (out_dir / "animation_doa_pvo_explication.gif")
    print(f"Export GIF en cours vers : {gif_path.name}...")
    writer = anim.PillowWriter(fps=fps)
    anim_obj.save(gif_path, writer=writer)
    print(f"GIF généré avec succès ({gif_path.stat().st_size / (1024*1024):.2f} Mo) !")

    # 2. Sauvegarde en lecteur vidéo HTML5 interactif
    html_path = output_html or (out_dir / "animation_interactive.html")
    print(f"Export HTML5 interactif en cours vers : {html_path.name}...")
    html_content = anim_obj.to_jshtml()
    with html_path.open("w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="utf-8">
    <title>Animation Pédagogique DOA-PVO vs Réactif</title>
    <style>
        body {{
            background-color: #0f172a;
            color: #f8fafc;
            font-family: system-ui, -apple-system, sans-serif;
            margin: 0;
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }}
        h1 {{ margin-bottom: 6px; font-size: 22px; color: #38bdf8; }}
        p {{ color: #94a3b8; margin-top: 0; max-width: 900px; text-align: center; line-height: 1.5; }}
        .player-container {{
            background: #1e293b;
            padding: 18px;
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            max-width: 100%;
        }}
    </style>
</head>
<body>
    <h1>Simulation Vidéo Interactive : Baseline Réactive vs DOA-PVO</h1>
    <p>Cette animation compare pas à pas la trajectoire d'un drone face à un obstacle oscillant. À droite, le drone DOA-PVO anticipe les positions futures (disques bleus en pointillés) pour amorcer son contournement bien avant le croisement critique.</p>
    <div class="player-container">
        {html_content}
    </div>
</body>
</html>""")
    print(f"Lecteur HTML5 interactif généré avec succès !")

    plt.close(fig)


if __name__ == "__main__":
    create_explanation_animation()
